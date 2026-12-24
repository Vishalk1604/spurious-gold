"""Generate (V_hull, descriptors) -> V_true training data for the correction
regressor, using procedurally generated shapes + the 9 real asset meshes.

For each shape x pose x view-subset we rasterize exact silhouettes, degrade
them slightly (to mimic segmentation-network errors), space-carve, and record
descriptors + true volume. Output: dataset/regressor/synth_hull_data.csv

Usage: python -m src.synth.gen_regressor_data [n_shapes]
"""
import csv, glob, os, sys

import cv2
import numpy as np
import trimesh

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.carving.space_carving import View, estimate_volume
from src.synth.procedural import random_shape, rest_pose
from src.synth.silhouette import rasterize_silhouette, rig_views
from src.paths import ROOT

OUT_CSV = f"{ROOT}/dataset/regressor/synth_hull_data.csv"
ASSET_DIR = f"{ROOT}/assets"
SIZE = 1024
FOV = 50.0             # matches the UE viewport; carving is crop-invariant so this
                       # only affects rasterization resolution, not the hull.
RADIUS = 18.6          # cm -- matches the UE rig radius (was 11-13; that mismatch
                       # shifted procedural hull ratios above the UE distribution).
VOXEL = 0.03
# same carving config as src/carving/validate_ue + web/pipeline (fixed world bounds,
# drop occluded views, allow_miss=1). Procedural masks are never empty, but we drop
# 0-2 random views per sample to mimic UE's occluded-view losses.
BOUNDS_MIN, BOUNDS_MAX = [-3, -3, 0], [3, 3, 3]
ALLOW_MISS = 1
SUBSETS = {"all12": list(range(12)), "rig9": [0, 1, 2, 3, 4, 8, 9, 10, 11],
           "rig5": [0, 1, 2, 3, 4]}


def degrade(mask, rng):
    """Mimic seg-net mask errors: 0-1 px morphology + boundary noise."""
    m = mask.astype(np.uint8)
    op = rng.integers(0, 3)
    if op == 1:
        m = cv2.erode(m, np.ones((3, 3), np.uint8))
    elif op == 2:
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    if rng.random() < 0.5:           # boundary speckle
        edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        noise = (rng.random(m.shape) < 0.3) & (edge > 0)
        m[noise] = 1 - m[noise]
    return m.astype(bool)


def real_meshes():
    for p in sorted(glob.glob(os.path.join(ASSET_DIR, "*.obj"))):
        try:
            m = trimesh.load(p, force="mesh")
            if m.is_watertight and m.volume > 1e-4:
                yield os.path.basename(p), m
        except Exception:
            continue


def rows_for_mesh(name, mesh, rng, n_poses=2):
    rows = []
    for pose_i in range(n_poses):
        m = mesh.copy()
        if pose_i > 0:
            m.apply_transform(trimesh.transformations.rotation_matrix(
                rng.uniform(0, 2 * np.pi), [0, 0, 1]))
            m = rest_pose(m)
        lo, hi = m.bounds
        aim = [0, 0, (hi[2] - lo[2]) / 2.0]
        cams = rig_views(aim, RADIUS, FOV, SIZE)
        masks = [degrade(rasterize_silhouette(m, K, R, t, SIZE), rng)
                 for K, R, t in cams]
        for sub, idx in SUBSETS.items():
            keep = list(idx)
            # mimic UE occluded-view losses: drop 0-1 view, preferring a low-elevation
            # side view (indices >=8 are the 18 deg ring) as real occlusion does.
            if len(keep) >= 8 and rng.random() < 0.6:
                low = [i for i in keep if i >= 8] or [i for i in keep if i != 0]
                if low:
                    keep.remove(int(rng.choice(low)))
            views = [View(K=cams[i][0], R=cams[i][1], t=cams[i][2],
                          mask=masks[i]) for i in keep]
            vh, desc, _ = estimate_volume(views, BOUNDS_MIN, BOUNDS_MAX, VOXEL,
                                          allow_miss=ALLOW_MISS)
            rows.append({"object": name, "variant": pose_i, "subset": sub,
                         "v_true_cm3": float(mesh.volume), **desc})
    return rows


def main():
    n_shapes = int(sys.argv[1]) if len(sys.argv) > 1 else 180
    rng = np.random.default_rng(7)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    rows = []
    for i in range(n_shapes):
        m, fam = random_shape(rng)
        rows += rows_for_mesh("proc_%03d_%s" % (i, fam), m, rng, n_poses=1)
        if (i + 1) % 20 == 0:
            print("procedural %d/%d" % (i + 1, n_shapes))
    for name, m in real_meshes():
        m = rest_pose(m.copy())
        rows += rows_for_mesh("real_" + name, m, rng, n_poses=3)
        print("real", name, "vol=%.4f" % m.volume)
    keys = sorted({k for r in rows for k in r})
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["v_true_cm3"] > 0]
    ratios = [r["v_hull_cm3"] / r["v_true_cm3"] for r in ok]
    print("wrote %s: %d rows, hull/true ratio median %.3f (p10 %.2f p90 %.2f)"
          % (OUT_CSV, len(rows), np.median(ratios), np.percentile(ratios, 10),
             np.percentile(ratios, 90)))


if __name__ == "__main__":
    main()
