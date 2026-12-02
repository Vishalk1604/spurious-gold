"""Exact-ground-truth check of the reconstruction methods in the REAL capture geometry.

Renders silhouettes of meshes with known volume (procedural coins/bars/rings/bangles/
pendants/nuts + the jewelry CAD assets) from a phone-like rig matching dataset/real
(1 near-top-down + 5 views at ~45 deg, ~28 cm, f ~3050 px = ~0.09 mm/px), perturbs the
masks (+-1 px) and poses (small jitter) like real captures, then reports V_method / V_true.

Optional --low adds 2 low-elevation (~15 deg) views to show what a capture change buys.

Run:  python -m src.recon.synth_check [--n 3] [--low] [--out runs/recon/synth.csv]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np
import trimesh

from src.carving.space_carving import View
from src.recon import hull as H
from src.recon.data import REPO
from src.synth import procedural as P
from src.synth.silhouette import lookat_cv

SIZE = 1400          # crop around the object; same focal as the real 4K phone images
FOCAL = 3050.0


def raster(mesh, K, R, t, size=SIZE):
    V = np.asarray(mesh.vertices, float)
    Xc = V @ R.T + t.reshape(1, 3)
    uv = (Xc @ K.T)
    uv = uv[:, :2] / uv[:, 2:3]
    F = np.asarray(mesh.faces)
    tris = np.round(uv[F] * 16).astype(np.int32)        # 4-bit sub-pixel precision
    m = np.zeros((size, size), np.uint8)
    for tri in tris:
        cv2.fillConvexPoly(m, tri, 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def rig(aim, rng, low=False):
    K = np.array([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1.0]])
    lay = [(rng.uniform(78, 89), rng.uniform(0, 360))]
    az0 = rng.uniform(0, 360)
    for i in range(5):
        lay.append((rng.uniform(38, 52), az0 + 72 * i + rng.uniform(-12, 12)))
    if low:
        for i in range(2):
            lay.append((rng.uniform(12, 18), az0 + 36 + 180 * i + rng.uniform(-10, 10)))
    out = []
    for el, az in lay:
        r = rng.uniform(25, 31)
        e, a = np.radians(el), np.radians(az)
        cam = np.array([aim[0] + r * np.cos(e) * np.cos(a), aim[1] + r * np.cos(e) * np.sin(a),
                        aim[2] + r * np.sin(e)])
        tgt = np.asarray(aim, float) + rng.normal(0, 0.3, 3) * [1, 1, 0]   # imperfect aim
        R, t = lookat_cv(cam, tgt)
        out.append((K, R, t))
    return out


def jitter_pose(R, t, rng, rot_deg=0.03, trans_cm=0.005):
    rv = rng.normal(0, np.radians(rot_deg), 3)
    dR, _ = cv2.Rodrigues(rv)
    return dR @ R, t + rng.normal(0, trans_cm, 3)


def degrade(m, rng):
    op = rng.integers(0, 3)
    k = np.ones((3, 3), np.uint8)
    if op == 1:
        return cv2.erode(m.astype(np.uint8), k).astype(bool)
    if op == 2:
        return cv2.dilate(m.astype(np.uint8), k).astype(bool)
    return m


def shapes(rng, n):
    out = []
    fams = {"coin": P.coin, "bar": P.bar, "band_ring": P.band_ring,
            "torus_bangle": P.torus_bangle, "pendant": P.pendant, "hex_nut": P.hex_nut}
    for fam, fn in fams.items():
        for i in range(n):
            m = fn(rng)
            target = {"torus_bangle": rng.uniform(2.0, 6.5)}.get(fam, rng.uniform(1.0, 2.6))
            m.apply_scale(target / float(np.max(m.extents)))
            out.append((f"{fam}_{i}", fam, P.rest_pose(m)))
    for p in sorted(glob.glob(os.path.join(REPO, "assets", "*.obj"))):
        js = p[:-4] + ".volume.json"
        if not os.path.exists(js):
            continue
        meta = json.load(open(js))
        m = trimesh.load(p, force="mesh")
        if not m.is_watertight or abs(m.volume) <= 0:
            continue
        # the cleaned assets/*.obj units vary; scale so the mesh matches volume.json (cm^3)
        m.apply_scale((float(meta["volume_cm3"]) / abs(float(m.volume))) ** (1 / 3))
        out.append((f"asset_{meta['name'][:18]}", "asset", P.rest_pose(m)))
    return out


def evaluate(views, cxy, vtrue):
    r = {}
    base = H.carve(views, [cxy[0] - 4, cxy[1] - 4, 0], [cxy[0] + 4, cxy[1] + 4, 5], 0.04,
                   allow_miss=1)
    r["hull_base"] = base.volume / vtrue                     # = current deploy config
    fh = H.fine_hull(views, cxy, voxel=0.01, allow_miss=0, tol_px=1)
    r["hull_fine"] = fh.volume / vtrue
    for tau in (0.95, 0.98, 0.99):
        c = H.height_cap(fh, views, cxy, tau=tau)
        r[f"cap{int(tau * 100)}"] = c["v_cap"] / vtrue
    r["voxel"] = fh.voxel
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, help="instances per procedural family")
    ap.add_argument("--low", action="store_true", help="add 2 low-elevation (~15 deg) views")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=os.path.join(REPO, "runs", "recon", "synth.csv"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []
    for name, fam, mesh in shapes(rng, args.n):
        vtrue = float(abs(mesh.volume))
        yaw = trimesh.transformations.rotation_matrix(rng.uniform(0, 2 * np.pi), [0, 0, 1])
        mesh = mesh.copy()
        mesh.apply_transform(yaw)
        cxy = (10.0, 7.0)
        mesh.apply_translation([cxy[0], cxy[1], 0])
        aim = [cxy[0], cxy[1], float(mesh.extents[2]) / 2]
        views = []
        for K, R, t in rig(aim, rng, low=args.low):
            m = degrade(raster(mesh, K, R, t), rng)
            Rj, tj = jitter_pose(R, t, rng)
            views.append(View(K=K, R=Rj, t=tj, mask=m))
        r = evaluate(views, cxy, vtrue)
        r.update(name=name, family=fam, v_true=vtrue, ext=" x ".join(f"{e:.2f}" for e in mesh.extents))
        rows.append(r)
        print(f"{name:26s} V={vtrue:7.4f}  base {r['hull_base']:5.2f}  fine {r['hull_fine']:5.2f}"
              f"  cap95 {r['cap95']:5.2f}  cap98 {r['cap98']:5.2f}  cap99 {r['cap99']:5.2f}"
              f"  [{r['ext']}]", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    keys = ["name", "family", "v_true", "ext", "voxel", "hull_base", "hull_fine",
            "cap95", "cap98", "cap99"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})
    print("\nmedian V/V_true by family (1.00 = perfect):")
    for fam in sorted({r["family"] for r in rows}):
        sub = [r for r in rows if r["family"] == fam]
        print(f"  {fam:13s} n={len(sub):2d} " + "  ".join(
            f"{k} {np.median([r[k] for r in sub]):5.2f}"
            for k in ("hull_base", "hull_fine", "cap95", "cap98", "cap99")))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
