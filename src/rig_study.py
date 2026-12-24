"""How few camera angles can the jig use and still carve accurately?

Space carving accuracy is a GEOMETRY question (view diversity), and we already proved
(src/capture_selfcheck.py) that ChArUco recovers pose to ~0.2px -- so here we study the
rig layout directly with true poses. For each candidate layout we carve the real asset
library (+ a cube/sphere) at several yaw orientations and report:

  - median hull/true ratio (the correction target),
  - CORR p90 %: residual after the best CONSTANT correction (a conservative floor; the
    real feature-based regressor does better),
  - ORIENT-CV %: how much the SAME object's ratio wobbles across orientations -- this is
    the part a regressor CANNOT fix (same shape features, different ratio), so it's the
    irreducible error and the number that really decides "how few views".

Turntable-style layouts (one elevation ring + optional top-down) are the easy-to-build
ones: fix the phone at one angle, spin the board/turntable to each azimuth.

Run:  python -m src.rig_study
"""
import glob
import numpy as np
import trimesh

from src.charuco import fov_intrinsics
from src.synth.silhouette import rasterize_silhouette, lookat_cv
from src.carving.space_carving import View, estimate_volume
from src.paths import ROOT

SIZE = 1024
HFOV = 60.0
RADIUS = 28.0
VOXEL = 0.05
CENTER = (7.0, 5.0)          # board centre (cm) for a 7x5 x 2cm board
YAWS = [0, 45, 90, 135, 180, 225, 270, 315]      # orientations per object


def ring(elev, n, az0=0.0):
    return [(elev, az0 + i * 360.0 / n) for i in range(n)]


LAYOUTS = {
    "9  two-ring (v2 baseline)":  [(90, 0)] + ring(45, 4) + ring(20, 4, 45),
    "TT 8@45 + nadir (9)":        [(90, 0)] + ring(45, 8),
    "TT 6@45 + nadir (7)":        [(90, 0)] + ring(45, 6),
    "TT 5@45 + nadir (6)":        [(90, 0)] + ring(45, 5),
    "TT 4@45 + nadir (5)":        [(90, 0)] + ring(45, 4),
    "TT 6@40 + nadir (7)":        [(90, 0)] + ring(40, 6),
    "TT 6@45  NO nadir (6)":      ring(45, 6),
    "TT 3@45 + nadir (4)":        [(90, 0)] + ring(45, 3),
}


def poses(layout, aim):
    out = []
    for el, az in layout:
        elr, azr = np.radians(el), np.radians(az)
        cam = np.array([aim[0] + RADIUS * np.cos(elr) * np.cos(azr),
                        aim[1] + RADIUS * np.cos(elr) * np.sin(azr),
                        aim[2] + RADIUS * np.sin(elr)])
        R, t = lookat_cv(cam, np.asarray(aim, float))
        out.append((R, t))
    return out


def load_objects():
    objs = []
    for p in sorted(glob.glob(f"{ROOT}/assets/*.obj")):
        try:
            m = trimesh.load(p, force="mesh")
            if m.is_watertight and 0.1 < abs(m.volume) < 60:   # skip sub-0.1cm3 (they abstain)
                objs.append((p.split("\\")[-1][:16], m, float(abs(m.volume))))
        except Exception:
            continue
    objs = objs[:7]
    objs.append(("cube2", trimesh.creation.box(extents=[2, 2, 2]), 8.0))
    objs.append(("sphere1.2", trimesh.creation.icosphere(subdivisions=4, radius=1.2),
                 4 / 3 * np.pi * 1.2**3))
    return objs


def ratio_for(mesh, vtrue, layout):
    ratios = []
    K, _ = fov_intrinsics(SIZE, SIZE, HFOV)
    for yaw in YAWS:
        m = mesh.copy()
        m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(yaw), [0, 0, 1]))
        m.apply_translation([CENTER[0] - m.centroid[0], CENTER[1] - m.centroid[1], -m.bounds[0][2]])
        aim = [CENTER[0], CENTER[1], (m.bounds[1][2] - m.bounds[0][2]) / 2.0]
        views = []
        for R, t in poses(layout, aim):
            mask = rasterize_silhouette(m, K, R, t, SIZE)
            if mask.sum() > 20:
                views.append(View(K=K, R=R, t=t, mask=mask))
        if len(views) < 3:
            continue
        h = max(4.0, (m.bounds[1] - m.bounds[0]).max())
        bmin = [CENTER[0] - h, CENTER[1] - h, 0.0]
        bmax = [CENTER[0] + h, CENTER[1] + h, h]
        vh, _, _ = estimate_volume(views, bmin, bmax, VOXEL, allow_miss=1)
        ratios.append(vh / vtrue)
    return ratios


def main():
    objs = load_objects()
    print("objects:", ", ".join(f"{n}({v:.2f})" for n, _, v in objs))
    print(f"\n{'layout':26s} {'views':>5s} {'med.ratio':>9s} {'CORR p90%':>9s} {'ORIENT-CV%':>10s}")
    print("-" * 64)
    rows = []
    for name, layout in LAYOUTS.items():
        all_r, orient_cv = [], []
        for _, m, v in objs:
            rs = ratio_for(m, v, layout)
            if len(rs) >= 2:
                all_r += rs
                orient_cv.append(100 * np.std(rs) / np.mean(rs))    # per-object across yaws
        all_r = np.array(all_r)
        med = np.median(all_r)
        corr = np.abs(all_r / med - 1)                              # best constant correction
        rows.append((name, len(layout), med, 100 * np.percentile(corr, 90), np.mean(orient_cv)))
    for name, nv, med, cp90, ocv in rows:
        print(f"{name:26s} {nv:5d} {med:9.3f} {cp90:9.1f} {ocv:10.1f}")
    print("\nORIENT-CV% = irreducible error (regressor can't fix orientation wobble). "
          "Lower is better. CORR p90% is a pessimistic floor; the real regressor beats it.")


if __name__ == "__main__":
    main()
