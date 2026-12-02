"""Fine-resolution GPU visual hull + silhouette-consistent HEIGHT CAP.

Why: with 1 top-down + ~5 views at ~45 deg, the silhouettes cannot tell a 0.8 mm coin from
a lens/cone several mm tall -- both project to the same masks, and the visual hull is the
LARGEST shape consistent with them, so it keeps the tall ghost (3-5x over-estimate on flat
coins/bars/bangles). Any shape between the true object and the hull is equally consistent,
so a PRIOR is needed. The prior here is the weakest useful one for items resting on a board:

    "the object is no taller than it must be to explain every silhouette pixel"

i.e. the hull truncated at the smallest height h* such that S_h = hull & {z <= h} still
re-projects onto (almost) every mask pixel in every view. For a coin/bar this is exactly
its thickness (the near-edge band of each 45-deg silhouette needs the full edge height);
for a blob (nugget, dome) h* is just its top, so S_h* == hull and nothing is lost. The cap
never ADDS volume, so it can only shrink the ghost.

Coverage is computed in one pass per view: Zmin_v(p) = lowest occupied voxel centre that
projects to pixel p. Pixel p is explained by S_h  <=>  Zmin_v(p) <= h.
"""
from __future__ import annotations

import dataclasses

import cv2
import numpy as np
import torch
from scipy import ndimage

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@dataclasses.dataclass
class Hull:
    occ: np.ndarray        # (nx, ny, nz) bool
    bmin: np.ndarray       # (3,) cm, corner of voxel (0,0,0)
    voxel: float           # cm

    @property
    def volume(self):
        return float(self.occ.sum()) * self.voxel ** 3

    def centers(self, idx=None):
        ijk = np.argwhere(self.occ) if idx is None else idx
        return self.bmin + (ijk + 0.5) * self.voxel

    def z_of_index(self, iz):
        return self.bmin[2] + (iz + 0.5) * self.voxel


def _gpu_masks(views, tol_px, soft_sigma=0.0):
    """Binary masks (uint8) or, with soft_sigma > 0, anti-aliased float masks sampled
    bilinearly so the silhouette boundary sits at sub-pixel precision (value 0.5)."""
    out = []
    for v in views:
        m = v.mask.astype(np.uint8)
        if tol_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
            m = cv2.dilate(m, k)
        if soft_sigma > 0:
            m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), soft_sigma)
        out.append(torch.from_numpy(m).to(DEV))
    return out


def _sample(m, u, w):
    """Mask value at continuous pixel coords (u, w): nearest for uint8, bilinear for float.
    Returns (inside bool, in_bounds bool)."""
    H, W = m.shape
    if m.dtype == torch.uint8:
        ui, wi = torch.round(u).long(), torch.round(w).long()
        ok = (ui >= 0) & (ui < W) & (wi >= 0) & (wi < H)
        inside = torch.zeros_like(ok)
        inside[ok] = m[wi[ok], ui[ok]] > 0
        return inside
    u0, w0 = torch.floor(u).long(), torch.floor(w).long()
    ok = (u0 >= 0) & (u0 < W - 1) & (w0 >= 0) & (w0 < H - 1)
    inside = torch.zeros_like(ok)
    a, b = u[ok] - u0[ok], w[ok] - w0[ok]
    uu, ww = u0[ok], w0[ok]
    val = ((1 - a) * (1 - b) * m[ww, uu] + a * (1 - b) * m[ww, uu + 1] +
           (1 - a) * b * m[ww + 1, uu] + a * b * m[ww + 1, uu + 1])
    inside[ok] = val >= 0.5
    return inside


def _proj_mats(views):
    K = torch.tensor(np.stack([v.K for v in views]), dtype=torch.float32, device=DEV)
    R = torch.tensor(np.stack([v.R for v in views]), dtype=torch.float32, device=DEV)
    t = torch.tensor(np.stack([np.asarray(v.t).reshape(3) for v in views]),
                     dtype=torch.float32, device=DEV)
    return K, R, t


def carve(views, bmin, bmax, voxel, allow_miss=0, tol_px=0, chunk=6_000_000, soft_sigma=0.0):
    """Visual hull on the GPU. A voxel survives if its centre projects inside the (tol_px-
    dilated) silhouette in >= n - allow_miss views. Returns Hull."""
    bmin = np.asarray(bmin, float)
    dims = np.maximum(np.ceil((np.asarray(bmax, float) - bmin) / voxel).astype(int), 1)
    nx, ny, nz = (int(d) for d in dims)
    N = nx * ny * nz
    masks = _gpu_masks(views, tol_px, soft_sigma)
    K, R, t = _proj_mats(views)
    need = len(views) - int(allow_miss)
    occ = torch.zeros(N, dtype=torch.bool, device=DEV)
    b0 = torch.tensor(bmin, dtype=torch.float32, device=DEV)
    for s in range(0, N, chunk):
        idx = torch.arange(s, min(N, s + chunk), device=DEV)
        ijk = torch.stack([idx // (ny * nz), (idx // nz) % ny, idx % nz], 1).float()
        X = b0 + (ijk + 0.5) * voxel
        hits = torch.zeros(idx.shape[0], dtype=torch.int16, device=DEV)
        for vi, m in enumerate(masks):
            Xc = X @ R[vi].T + t[vi]
            uvw = Xc @ K[vi].T
            z = uvw[:, 2].clamp_min(1e-9)
            inside = _sample(m, uvw[:, 0] / z, uvw[:, 1] / z) & (Xc[:, 2] > 1e-6)
            hits += inside.to(torch.int16)
        occ[s:s + idx.shape[0]] = hits >= need
    return Hull(occ=occ.view(nx, ny, nz).cpu().numpy(), bmin=bmin, voxel=float(voxel))


def keep_main_components(h: Hull, min_frac=0.05):
    """Drop floaters: keep connected components >= min_frac of the largest (26-conn)."""
    lab, n = ndimage.label(h.occ, structure=np.ones((3, 3, 3), bool))
    if n <= 1:
        return h
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    keep = np.nonzero(sizes >= min_frac * sizes.max())[0] + 1
    return Hull(occ=np.isin(lab, keep), bmin=h.bmin, voxel=h.voxel)


def fine_hull(views, center_xy, voxel=0.01, allow_miss=0, tol_px=0, half_xy=4.0,
              height=5.0, coarse=0.04, max_vox=90e6, pad=0.08, soft_sigma=0.0):
    """Coarse robust carve over the standard capture bounds to find the object's bbox, then
    a fine carve of just that bbox. Voxel grows if the bbox would exceed max_vox voxels."""
    cx, cy = center_xy
    c = carve(views, [cx - half_xy, cy - half_xy, 0.0], [cx + half_xy, cy + half_xy, height],
              coarse, allow_miss=1, tol_px=max(tol_px, 1))
    c = keep_main_components(c, min_frac=0.10)
    if not c.occ.any():
        return c
    ijk = np.argwhere(c.occ)
    lo = c.bmin + ijk.min(0) * c.voxel - pad
    hi = c.bmin + (ijk.max(0) + 1) * c.voxel + pad
    lo[2] = 0.0
    vol = float(np.prod(hi - lo))
    voxel = max(voxel, (vol / max_vox) ** (1 / 3))
    f = carve(views, lo, hi, voxel, allow_miss=allow_miss, tol_px=tol_px, soft_sigma=soft_sigma)
    return keep_main_components(f)


def _hull_in_mask(h: Hull, v):
    """Fraction of h's voxel centres that project inside view v's mask."""
    pts = h.centers()
    if len(pts) == 0:
        return float("nan")
    Xc = pts @ v.R.T + np.asarray(v.t).reshape(1, 3)
    uv = Xc @ v.K.T
    uv = uv[:, :2] / uv[:, 2:3]
    Hh, W = v.mask.shape
    ui, wi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (ui >= 0) & (ui < W) & (wi >= 0) & (wi < Hh)
    inside = np.zeros(len(pts), bool)
    inside[ok] = v.mask[wi[ok], ui[ok]]
    return float(inside.mean())


def reject_inconsistent_views(views, center_xy, min_views=4, grow=2.0, max_in_mask=0.5,
                              voxel=0.04, tol_px=1, max_drop=2):
    """Drop views whose silhouette contradicts the others (a mislabelled/misplaced mask, an
    under-segmented mask, or a bad pose). One such view makes a strict hull collapse.

    View v is rejected when, compared with leaving out any other view,
      - leaving v out grows the strict hull by > `grow` x the median leave-one-out volume
        (v is carving away what every other view agrees on), AND
      - < `max_in_mask` of the other views' hull projects inside v's mask.
    A legitimate top view of a ring/bangle carves a lot too, but the others' hull still
    mostly lands inside it, so it is kept. Returns (kept_views, dropped_indices)."""
    cx, cy = center_xy
    idx = list(range(len(views)))
    dropped = []
    while len(idx) > min_views and len(dropped) < max_drop:
        vols, inm = [], []
        for i in idx:
            others = [views[j] for j in idx if j != i]
            h = keep_main_components(carve(others, [cx - 4, cy - 4, 0], [cx + 4, cy + 4, 5],
                                           voxel, allow_miss=0, tol_px=tol_px), 0.10)
            vols.append(h.volume)
            inm.append(_hull_in_mask(h, views[i]))
        vols = np.array(vols)
        med = float(np.median(vols))
        k = int(np.argmax(vols))
        bad_grow = vols[k] > grow * max(med, 1e-9)
        bad_fit = not (inm[k] >= max_in_mask)            # nan (others' hull empty) -> bad
        if not (bad_grow and bad_fit):
            break
        dropped.append(idx.pop(k))
    return [views[i] for i in idx], dropped


# ---------------------------------------------------------------- height cap -----------
def zmin_per_view(h: Hull, views, ds=2):
    """For each view: (zmin over the view's ds-downsampled mask pixels, inf where no voxel)."""
    pts = torch.tensor(h.centers(), dtype=torch.float32, device=DEV)
    K, R, t = _proj_mats(views)
    out = []
    for vi, v in enumerate(views):
        H, W = v.mask.shape
        Hd, Wd = (H + ds - 1) // ds, (W + ds - 1) // ds
        m = cv2.resize(v.mask.astype(np.float32), (Wd, Hd), interpolation=cv2.INTER_AREA) > 0.5
        Xc = pts @ R[vi].T + t[vi]
        uvw = Xc @ K[vi].T
        z = uvw[:, 2].clamp_min(1e-9)
        u = torch.floor(uvw[:, 0] / z / ds).long()
        w = torch.floor(uvw[:, 1] / z / ds).long()
        ok = (u >= 0) & (u < Wd) & (w >= 0) & (w < Hd)
        zbuf = torch.full((Hd * Wd,), float("inf"), device=DEV)
        zbuf.scatter_reduce_(0, (w[ok] * Wd + u[ok]), pts[ok, 2], reduce="amin")
        zb = zbuf.view(Hd, Wd).cpu().numpy()
        out.append(zb[m])
    return out


def view_elevations(views, center_xy):
    el = []
    for v in views:
        C = -v.R.T @ np.asarray(v.t).reshape(3)
        el.append(float(np.degrees(np.arctan2(C[2], np.hypot(C[0] - center_xy[0],
                                                               C[1] - center_xy[1])))))
    return np.array(el)


def height_cap(h: Hull, views, center_xy, tau=0.98, ds=2, side_max_elev=70.0, quantile=None):
    """Smallest h* with coverage >= tau in the side views (the top view can't constrain
    height). Coverage is normalised by what the full hull explains, so mask pixels the hull
    itself misses (mask noise) don't count against the cap. Returns dict."""
    zs = zmin_per_view(h, views, ds=ds)
    el = view_elevations(views, center_xy)
    side = [i for i in range(len(views)) if el[i] < side_max_elev] or list(range(len(views)))
    zcol = np.argwhere(h.occ)[:, 2]
    if zcol.size == 0:
        return {"h_cap": 0.0, "v_cap": 0.0, "per_view_h": []}
    hs = h.z_of_index(np.arange(zcol.max() + 1))
    per_view = []
    for i in side:
        z = zs[i]
        z = z[np.isfinite(z)]
        if z.size == 0:
            continue
        # smallest h whose coverage reaches tau = the tau-quantile of zmin
        per_view.append(float(np.quantile(z, tau)))
    if not per_view:
        return {"h_cap": float(hs[-1]), "v_cap": h.volume, "per_view_h": []}
    hcap = float(np.max(per_view) if quantile is None else np.quantile(per_view, quantile))
    keep = h.z_of_index(zcol) <= hcap + 1e-9
    v_cap = float(keep.sum()) * h.voxel ** 3
    return {"h_cap": hcap, "v_cap": v_cap, "per_view_h": per_view,
            "h_top": float(hs[-1]), "side_views": len(per_view)}


def capped(h: Hull, hcap):
    iz = np.arange(h.occ.shape[2])
    keep = h.z_of_index(iz) <= hcap + 1e-9
    occ = h.occ.copy()
    occ[:, :, ~keep] = False
    return Hull(occ=occ, bmin=h.bmin, voxel=h.voxel)
