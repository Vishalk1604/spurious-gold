"""Generate correction-regressor training data in the PHONE-CAPTURE geometry.

The v2 regressor was fit on the 12-camera UE rig. The phone/jig path (run_images_charuco)
carves board-relative from ~6 views (1 top-down + a ~45 deg ring) with poses from ChArUco.
Those are different hull statistics, so the volume correction must be RE-FIT for this
geometry -- this script produces the matched dataset.

We simulate realistic, IMPERFECT captures: radius/elevation/azimuth jitter, an odd 4-6 side
shots, and an occasionally-missing top-down, so the correction is robust to handheld/turntable
capture. Object rests at the board centre; we carve with the exact bounds/voxel/allow_miss
run_images_charuco uses. Output: dataset/regressor/capture_hull_data.csv (rows tagged
proc_* / real_* so training can leave-one-real-object-out).

Run:  python -m src.synth.gen_capture_data [n_proc]
"""
import csv
import glob
import os
import sys

import cv2
import numpy as np
import trimesh

from src.charuco import BoardSpec, fov_intrinsics, make_board_cm
from src.synth.procedural import random_shape, rest_pose
from src.synth.silhouette import rasterize_silhouette, lookat_cv
from src.carving.space_carving import View, estimate_volume, view_geometry
from src.paths import ROOT

OUT = f"{ROOT}/dataset/regressor/capture_hull_data.csv"
ASSETS = f"{ROOT}/assets"
SIZE, HFOV = 1024, 62.0
VOXEL, ALLOW_MISS = 0.04, 1          # allow_miss=1: tolerate the single worst view per voxel,
                                     # matching real ~0.92-IoU seg masks (strict AND erodes the
                                     # hull when one view under-segments). Must match
                                     # run_images_charuco's CAPTURE_ALLOW_MISS.
HALF_XY, HEIGHT = 4.0, 5.0           # board-relative bounds, matches run_images_charuco


def degrade(mask, rng):
    m = mask.astype(np.uint8)
    op = rng.integers(0, 3)
    if op == 1:
        m = cv2.erode(m, np.ones((3, 3), np.uint8))
    elif op == 2:
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    return m.astype(bool)


def capture_poses(aim, rng):
    """FREEHAND capture (guided walk-around, no jig): a person circles the object taking
    4-8 shots at varied elevations/distances, usually incl. one high/top shot. Randomized
    hard so the regressor (with view-geometry features) adapts to whatever it gets."""
    K, _ = fov_intrinsics(SIZE, SIZE, HFOV)
    layout = []
    if rng.random() < 0.9:                                    # a high/top-ish shot, usually
        layout.append((rng.uniform(65, 90), rng.uniform(0, 360)))
    n_side = int(rng.integers(3, 7))                          # 3-6 side shots
    az0 = rng.uniform(0, 360)
    arc = rng.uniform(200, 360)                               # sometimes only a partial orbit
    for i in range(n_side):
        az = az0 + (i / max(n_side - 1, 1)) * arc + rng.uniform(-15, 15)
        layout.append((rng.uniform(25, 60), az))
    out = []
    for el, az in layout:
        r = rng.uniform(20, 38)                               # handheld distance varies
        elr, azr = np.radians(el), np.radians(az)
        cam = np.array([aim[0] + r * np.cos(elr) * np.cos(azr),
                        aim[1] + r * np.cos(elr) * np.sin(azr),
                        aim[2] + r * np.sin(elr)])
        R, t = lookat_cv(cam, np.asarray(aim, float))
        out.append((K, R, t))
    return out


def rows_for_mesh(name, mesh, cxy, rng, n_orient=2):
    rows = []
    vtrue = float(abs(mesh.volume))
    for _ in range(n_orient):
        m = mesh.copy()
        m.apply_transform(trimesh.transformations.rotation_matrix(rng.uniform(0, 2 * np.pi), [0, 0, 1]))
        m = rest_pose(m)
        m.apply_translation([cxy[0] - m.centroid[0], cxy[1] - m.centroid[1], -m.bounds[0][2]])
        aim = [cxy[0], cxy[1], (m.bounds[1][2] - m.bounds[0][2]) / 2.0]
        cams = capture_poses(aim, rng)
        views = []
        for K, R, t in cams:
            mask = degrade(rasterize_silhouette(m, K, R, t, SIZE), rng)
            if mask.sum() > 20:
                views.append(View(K=K, R=R, t=t, mask=mask))
        if len(views) < 3:
            continue
        bmin = [cxy[0] - HALF_XY, cxy[1] - HALF_XY, 0.0]
        bmax = [cxy[0] + HALF_XY, cxy[1] + HALF_XY, HEIGHT]
        _, desc, _ = estimate_volume(views, bmin, bmax, VOXEL, allow_miss=ALLOW_MISS)
        desc.update(view_geometry(views, center_xy=(cxy[0], cxy[1])))
        rows.append({"object": name, "v_true_cm3": vtrue, **desc})
    return rows


def main():
    n_proc = int(sys.argv[1]) if len(sys.argv) > 1 else 160
    rng = np.random.default_rng(11)
    cxy = make_board_cm(BoardSpec()).getChessboardCorners()[:, :2].mean(axis=0)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = []
    for i in range(n_proc):
        m, fam = random_shape(rng)
        rows += rows_for_mesh(f"proc_{i:03d}_{fam}", m, cxy, rng, n_orient=1)
        if (i + 1) % 20 == 0:
            print(f"procedural {i+1}/{n_proc}  (rows so far {len(rows)})", flush=True)
    for p in sorted(glob.glob(os.path.join(ASSETS, "*.obj"))):
        try:
            mm = trimesh.load(p, force="mesh")
            if mm.is_watertight and abs(mm.volume) > 0.02:
                rows += rows_for_mesh("real_" + os.path.basename(p)[:14], mm, cxy, rng, n_orient=3)
                print("real", os.path.basename(p), "vol=%.3f" % abs(mm.volume), flush=True)
        except Exception:
            continue
    keys = sorted({k for r in rows for k in r})
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    ok = [r for r in rows if r["v_true_cm3"] > 0 and float(r["v_hull_cm3"]) > 0.01]
    ratios = [float(r["v_hull_cm3"]) / r["v_true_cm3"] for r in ok]
    print(f"\nwrote {OUT}: {len(rows)} rows | capture hull/true ratio median {np.median(ratios):.3f} "
          f"(p10 {np.percentile(ratios,10):.2f} p90 {np.percentile(ratios,90):.2f})")


if __name__ == "__main__":
    main()
