"""Display mesh: a smooth, photo-coloured, volume-consistent surface for the 3D viewer.

The measuring path is unchanged (hull -> correction regressor -> density). This module turns
the same calibrated capture into a surface that looks like the piece instead of a voxel blob:

 1. fine strict hull (0.1 mm voxels, inconsistent views dropped) + silhouette height cap,
    which removes the tall "ghost" the hull keeps above flat coins and bars
 2. smooth iso-surface: Gaussian-blurred occupancy -> marching cubes -> Taubin smoothing
    (removes the voxel staircase without shrinking the shape)
 3. optional z-scale about the board plane so the mesh volume equals the MEASURED volume
    (the corrected volume the screen reports). Scaling only z keeps the top-view footprint,
    the most accurate silhouette, exactly as captured.
 4. colour every vertex from the photos: views where it is visible (splatted z-buffer) and
    inside the mask, weighted by how squarely the view sees it, so the coin face, engraving
    and real gold tone come from the capture rather than a material preset.

Run:  python -m src.recon.display_mesh --objects 01,05,10,12 --out site/lab/data
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import struct
import time

import cv2
import numpy as np
import torch
import trimesh
from scipy import ndimage, sparse
from skimage import measure

from src.recon import hull as H
from src.recon.data import REPO, load_capture

DEV = H.DEV


# ------------------------------------------------------------------ geometry -----------
def carve_object(obj, masks="seg", reject=True, solid=False):
    """Same hull the benchmarks use: robust view rejection, fine strict hull, height cap.
    solid: the piece has no opening, so any hole in an outline is a highlight; fill it."""
    cap = load_capture(obj, masks=masks)
    if solid:
        cap = dataclasses.replace(cap, views=[
            dataclasses.replace(v, mask=ndimage.binary_fill_holes(v.mask)) for v in cap.views])
    kept, dropped = (H.reject_inconsistent_views(cap.views, cap.center_xy) if reject
                     else (cap.views, []))
    keep = [i for i in range(len(cap.views)) if i not in dropped]
    cap = dataclasses.replace(cap, views=kept, names=[cap.names[i] for i in keep],
                              paths=[cap.paths[i] for i in keep])
    fh = H.fine_hull(cap.views, cap.center_xy, voxel=0.01, allow_miss=0, tol_px=1)
    c = H.height_cap(fh, cap.views, cap.center_xy, tau=0.98)
    return cap, fh, H.capped(fh, c["h_cap"]), c


def _step_for(occ, max_surface=180_000):
    surf = int((occ & ~ndimage.binary_erosion(occ)).sum())
    return 1 if surf <= max_surface else 2 if surf <= 4 * max_surface else 3


def iso_surface(h: H.Hull, sigma=1.0, step=None, taubin=10):
    """Closed triangle mesh (cm, board frame) of a hull. sigma=0 gives the raw staircase."""
    pad = 3
    occ = np.pad(h.occ, pad)
    step = step or _step_for(h.occ)
    f = ndimage.gaussian_filter(occ.astype(np.float32), sigma) if sigma > 0 else occ.astype(np.float32)
    v, faces, _, _ = measure.marching_cubes(f, 0.5, step_size=step, allow_degenerate=False)
    v = h.bmin + (v - pad + 0.5) * h.voxel
    m = trimesh.Trimesh(v, faces, process=True)
    if m.volume < 0:
        m.invert()
    if taubin:
        trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=taubin)
    return m


def open_to_volume(h: H.Hull, target, radii=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16), min_footprint=0.97):
    """Round the hull toward `target` volume by morphological opening with a ball (the union
    of all balls of radius r that fit inside the hull). A visual hull from few views is a
    box-like intersection of silhouette cones: square-edged bands and thin wedge-shaped
    ghosts. Opening removes exactly those, never adds volume, and stops before it would
    eat into the top-view footprint (the most reliable silhouette) or overshoot the target.
    Returns (hull, radius_cm)."""
    if h.volume <= target:
        return h, 0.0
    occ = np.pad(h.occ, 1)
    din = ndimage.distance_transform_edt(occ)
    foot0 = h.occ.any(axis=2).sum()
    best, rbest = h, 0.0
    for r in radii:
        core = din > r
        if not core.any():
            break
        op = (ndimage.distance_transform_edt(~core) <= r)[1:-1, 1:-1, 1:-1] & h.occ
        cand = H.Hull(occ=op, bmin=h.bmin, voxel=h.voxel)
        if cand.volume < target or op.any(axis=2).sum() < min_footprint * foot0:
            break
        best, rbest = cand, r * h.voxel
    return best, rbest


def scale_z_to_volume(m: trimesh.Trimesh, target):
    """Scale heights about the board plane so the closed mesh encloses `target` cm^3."""
    s = float(target) / max(m.volume, 1e-12)
    v = m.vertices.copy()
    v[:, 2] *= s
    out = trimesh.Trimesh(v, m.faces.copy(), process=False)
    return out, s


# ------------------------------------------------------------------- colour ------------
def _img(images, i):
    """images: a list of BGR arrays, or a callable i -> BGR array (e.g. Capture.image)."""
    return images(i) if callable(images) else images[i]


def _view_gains(views, images, erode_px):
    """Per-view brightness gain so auto-exposure differences don't blotch the texture."""
    lum = []
    for i, v in enumerate(views):
        img = _img(images, i)
        m = cv2.erode(v.mask.astype(np.uint8), np.ones((erode_px, erode_px), np.uint8)) > 0
        lum.append(float(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[m])) if m.any() else np.nan)
    lum = np.array(lum)
    ref = np.nanmedian(lum)
    return np.clip(ref / np.where(np.isfinite(lum), lum, ref), 0.7, 1.4)


def vertex_colors(m: trimesh.Trimesh, views, images, ds=4, power=3.0, zeps=0.05, erode_px=7,
                  gain=True):
    """RGB uint8 per vertex from the capture photos (aligned with `views`).
    Returns (colors, seen_fraction)."""
    V = torch.tensor(m.vertices, dtype=torch.float32, device=DEV)
    N = torch.tensor(np.asarray(m.vertex_normals), dtype=torch.float32, device=DEV)
    nv = V.shape[0]
    acc = torch.zeros(nv, 3, device=DEV)
    wsum = torch.zeros(nv, device=DEV)
    gains = _view_gains(views, images, erode_px) if gain else np.ones(len(views))
    k = np.ones((erode_px, erode_px), np.uint8)
    for i, view in enumerate(views):
        img = _img(images, i)
        Hh, W = img.shape[:2]
        R = torch.tensor(view.R, dtype=torch.float32, device=DEV)
        t = torch.tensor(np.asarray(view.t).reshape(3), dtype=torch.float32, device=DEV)
        K = torch.tensor(view.K, dtype=torch.float32, device=DEV)
        Xc = V @ R.T + t
        z = Xc[:, 2]
        uvw = Xc @ K.T
        u, w = uvw[:, 0] / z.clamp_min(1e-6), uvw[:, 1] / z.clamp_min(1e-6)
        inside = (z > 1e-4) & (u >= 0) & (u < W - 1) & (w >= 0) & (w < Hh - 1)
        # splatted z-buffer at 1/ds resolution: nearest surface depth per coarse pixel
        Wd, Hd = (W + ds - 1) // ds, (Hh + ds - 1) // ds
        pix = (w / ds).long().clamp(0, Hd - 1) * Wd + (u / ds).long().clamp(0, Wd - 1)
        zb = torch.full((Hd * Wd,), float("inf"), device=DEV)
        zb.scatter_reduce_(0, pix[inside], z[inside], reduce="amin")
        visible = inside & (z <= zb[pix] + zeps)
        # facing weight: how squarely this camera sees the surface
        C = -(R.T @ t)
        d = C - V
        d = d / d.norm(dim=1, keepdim=True)
        facing = (N * d).sum(1).clamp_min(0)
        # only colour from pixels the segmentation calls "gold" (eroded off the board edge)
        mk = torch.tensor(cv2.erode(view.mask.astype(np.uint8), k) > 0, device=DEV)
        ui, wi = u.round().long().clamp(0, W - 1), w.round().long().clamp(0, Hh - 1)
        inmask = mk[wi, ui]
        wgt = facing.pow(power) * (visible & inmask).float()
        sel = wgt > 0
        if not sel.any():
            continue
        rgb = _bilinear(img, u[sel].cpu().numpy(), w[sel].cpu().numpy())[:, ::-1]
        rgb = torch.tensor(np.ascontiguousarray(rgb) * gains[i], dtype=torch.float32, device=DEV)
        acc[sel] += rgb * wgt[sel, None]
        wsum[sel] += wgt[sel]
    seen = (wsum > 0).cpu().numpy()
    col = (acc / wsum.clamp_min(1e-9)[:, None]).clamp(0, 255).cpu().numpy()
    col = _fill_unseen(m, col, seen)
    return col.round().astype(np.uint8), float(seen.mean())


def _bilinear(img, u, w):
    """Bilinear sample of an HxWx3 uint8 image at float pixel coords -> (n, 3) float32."""
    Hh, W = img.shape[:2]
    x0 = np.clip(np.floor(u).astype(int), 0, W - 2)
    y0 = np.clip(np.floor(w).astype(int), 0, Hh - 2)
    fx = (u - x0).astype(np.float32)[:, None]
    fy = (w - y0).astype(np.float32)[:, None]
    p = lambda yy, xx: img[yy, xx].astype(np.float32)
    top = p(y0, x0) * (1 - fx) + p(y0, x0 + 1) * fx
    bot = p(y0 + 1, x0) * (1 - fx) + p(y0 + 1, x0 + 1) * fx
    return top * (1 - fy) + bot * fy


def _fill_unseen(m, col, seen, iters=200):
    """Diffuse colour from seen vertices into unseen ones (the hidden underside, deep holes)."""
    if seen.all():
        return col
    e = m.edges_unique
    n = len(m.vertices)
    A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                          shape=(n, n)).tocsr()
    known = seen.copy()
    col = col.copy()
    for _ in range(iters):
        if known.all():
            break
        s = A @ (col * known[:, None])
        c = A @ known.astype(float)
        new = (~known) & (c > 0)
        col[new] = s[new] / c[new, None]
        known |= new
    if not known.all():
        col[~known] = np.median(col[seen], axis=0)
    return col


# ------------------------------------------------------------------- checks ------------
def silhouette_iou(m: trimesh.Trimesh, views, ds=4, n_samples=400_000):
    """Mean IoU between the mesh's re-projected silhouette and each view's mask (1/ds res)."""
    pts, _ = trimesh.sample.sample_surface(m, n_samples, seed=0)
    out = []
    for view in views:
        Hh, W = view.mask.shape
        Hd, Wd = (Hh + ds - 1) // ds, (W + ds - 1) // ds
        Xc = pts @ view.R.T + np.asarray(view.t).reshape(1, 3)
        uv = Xc @ view.K.T
        u, w = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
        ok = (u >= 0) & (u < W) & (w >= 0) & (w < Hh)
        sil = np.zeros((Hd, Wd), np.uint8)
        sil[(w[ok] / ds).astype(int), (u[ok] / ds).astype(int)] = 1
        sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0   # keep real holes
        msk = cv2.resize(view.mask.astype(np.float32), (Wd, Hd), interpolation=cv2.INTER_AREA) > 0.5
        inter, union = (sil & msk).sum(), (sil | msk).sum()
        out.append(inter / union if union else np.nan)
    return float(np.nanmean(out)), [round(float(x), 3) for x in out]


# ------------------------------------------------------------------- export ------------
def write_bin(path, m: trimesh.Trimesh, colors=None):
    """<III nv nf has_color> | float32 xyz (cm, centred in x/y, board at z=0) | uint32 faces |
    uint8 rgb. Loaded by site/lab (z-up; the viewer rotates to y-up)."""
    v = np.asarray(m.vertices, np.float32).copy()
    lo, hi = v.min(0), v.max(0)
    v[:, :2] -= (lo[:2] + hi[:2]) / 2
    v[:, 2] -= lo[2]
    f = np.asarray(m.faces, np.uint32)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", len(v), len(f), 0 if colors is None else 1))
        fh.write(v.tobytes())
        fh.write(f.tobytes())
        if colors is not None:
            fh.write(np.asarray(colors, np.uint8).tobytes())


# ------------------------------------------------------------- app entry point ---------
def build_display(views, images, center_xy, v_target=None, voxel=0.015, reject=True,
                  sigma=1.0, taubin=10, min_hull_frac=0.15, v_hull_ref=None):
    """Display mesh for the app's 3D viewer from in-memory views + their BGR photos.

    v_target: the volume the screen reports (corrected), or None to leave the size as
    carved. v_hull_ref: the deploy hull volume; if the strict hull here collapses below
    min_hull_frac of it (a bad mask the rejection missed) we return None so the caller
    can fall back. Returns (mesh, colors uint8 (n,3), info dict) or None."""
    images = list(images) if not callable(images) else images
    if reject and len(views) > 4:
        kept, dropped = H.reject_inconsistent_views(views, center_xy)
    else:
        kept, dropped = list(views), []
    keep = [i for i in range(len(views)) if i not in dropped]
    imgs = [_img(images, i) for i in keep]
    fh = H.fine_hull(kept, center_xy, voxel=voxel, allow_miss=0, tol_px=1)
    if not fh.occ.any() or (v_hull_ref and fh.volume < min_hull_frac * v_hull_ref):
        return None
    c = H.height_cap(fh, kept, center_xy, tau=0.98)
    ch = H.capped(fh, c["h_cap"])
    m = iso_surface(ch, sigma=sigma, step=1, taubin=taubin)
    s = 1.0
    if v_target:
        m, s = scale_z_to_volume(m, v_target)
    col, seen = vertex_colors(m, kept, imgs)
    info = {"views_used": len(kept), "views_dropped": len(dropped),
            "voxel_cm": round(float(fh.voxel), 4), "v_hull_fine": round(fh.volume, 4),
            "v_capped": round(ch.volume, 4), "height_scale": round(float(s), 3),
            "photo_coverage": round(seen, 3)}
    return m, col, info


def mesh_payload(m: trimesh.Trimesh, colors=None, **info):
    """Compact JSON for web/static/voxel_viewer.js: base64 float32 positions (cm, mean-
    centred, z-up), uint32 triangle indices and uint8 sRGB vertex colours."""
    import base64
    v = np.asarray(m.vertices, np.float32)
    v = v - v.mean(axis=0)
    out = {"format": "b64", "n_vert": int(len(v)), "n_tri": int(len(m.faces)),
           "positions_b64": base64.b64encode(np.ascontiguousarray(v).tobytes()).decode(),
           "indices_b64": base64.b64encode(np.asarray(m.faces, np.uint32).tobytes()).decode()}
    if colors is not None:
        out["colors_b64"] = base64.b64encode(np.asarray(colors, np.uint8).tobytes()).decode()
    out.update(info)
    return out


def build(obj, out_dir, masks="seg", target="true", reject=True, solid=False):
    t0 = time.time()
    cap, fh, ch, c = carve_object(obj, masks, reject, solid)
    before = iso_surface(fh, sigma=0, taubin=0)                 # what the viewer shows today
    smooth = iso_surface(ch, sigma=1.0, taubin=10)
    v_target = cap.v_true if target == "true" else float(target)
    oh, r_open = open_to_volume(ch, v_target)
    rounded = iso_surface(oh, sigma=1.0, taubin=10) if r_open > 0 else smooth
    final, s = scale_z_to_volume(rounded, v_target)             # small residual only
    squash, _ = scale_z_to_volume(smooth, v_target)             # z-only alternative, for comparison
    iou_squash, _ = silhouette_iou(squash, cap.views)
    col, seen = vertex_colors(final, cap.views, cap.image)
    iou_hull, _ = silhouette_iou(before, cap.views)
    iou_smooth, _ = silhouette_iou(smooth, cap.views)
    iou_final, per_view = silhouette_iou(final, cap.views)
    os.makedirs(out_dir, exist_ok=True)
    write_bin(os.path.join(out_dir, f"{obj}_before.bin"), before)
    write_bin(os.path.join(out_dir, f"{obj}_after.bin"), final, col)
    r = {"object": obj, "type": cap.meta.get("type", cap.meta.get("item_type", "")),
         "weight_g": cap.meta.get("weight_g"), "karat": cap.meta.get("declared_karat"),
         "views": len(cap.views), "v_true": round(cap.v_true, 4),
         "v_hull": round(fh.volume, 4), "v_capped": round(ch.volume, 4),
         "v_smooth": round(float(smooth.volume), 4), "v_final": round(float(final.volume), 4),
         "z_scale": round(s, 3), "h_cap_mm": round(10 * c["h_cap"], 2),
         "open_r_mm": round(10 * r_open, 2), "v_open": round(oh.volume, 4),
         "iou_squash_only": round(iou_squash, 3),
         "iou_hull": round(iou_hull, 3), "iou_smooth": round(iou_smooth, 3),
         "iou_final": round(iou_final, 3), "iou_final_views": per_view,
         "seen_frac": round(seen, 3), "faces_before": int(len(before.faces)),
         "faces_after": int(len(final.faces)), "secs": round(time.time() - t0, 1)}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", default="01,05,10,12")
    ap.add_argument("--masks", default="seg", choices=["hand", "seg"])
    ap.add_argument("--out", default=os.path.join(REPO, "site", "lab", "data"))
    ap.add_argument("--solid", action="store_true", help="fill holes in the outlines (coins, bars)")
    ap.add_argument("--no-reject", action="store_true", help="keep every view")
    args = ap.parse_args()
    rows = []
    for o in args.objects.split(","):
        r = build(o, args.out, args.masks, reject=not args.no_reject, solid=args.solid)
        rows.append(r)
        print(f"{o}: V true {r['v_true']:.3f} | hull {r['v_hull']:.3f} capped {r['v_capped']:.3f} "
              f"open r={r['open_r_mm']}mm {r['v_open']:.3f} -> final {r['v_final']:.3f} (z x{r['z_scale']}) | "
              f"IoU hull {r['iou_hull']} smooth {r['iou_smooth']} squash-only {r['iou_squash_only']} "
              f"final {r['iou_final']} | "
              f"seen {r['seen_frac']:.0%} | faces {r['faces_before']}->{r['faces_after']} | {r['secs']}s",
              flush=True)
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
