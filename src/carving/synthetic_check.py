"""Offline validation of the space-carving engine on objects of KNOWN volume.

No UE, no real photos needed. We place a primitive (cube/sphere) of exact known
volume at the world origin, synthesize calibrated camera views, render their
silhouettes analytically, carve, and compare V_hull to ground truth.

Run:  python -m src.carving.synthetic_check
Use it to choose voxel size + number of views before wiring up UE.
"""
from __future__ import annotations

import numpy as np
import cv2

from .space_carving import View, estimate_volume


def look_at(eye, target=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0)):
    """world->camera (R, t), OpenCV convention (+z forward, +y down)."""
    eye = np.asarray(eye, float); target = np.asarray(target, float); up = np.asarray(up, float)
    z = target - eye; z /= np.linalg.norm(z)
    if abs(float(z @ up)) > 0.999:                 # looking straight up/down
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)
    t = -R @ eye
    return R, t


def intrinsics(fx=2000.0, w=1024, h=1024):
    return np.array([[fx, 0, w / 2.0], [0, fx, h / 2.0], [0, 0, 1.0]]), w, h


def camera_positions(n_views, radius=0.15, min_elev_deg=10.0):
    """Evenly spread eyes over the upper hemisphere (Fibonacci spiral) from
    min_elev_deg up to the top. Lower min_elev -> more near-horizontal views, which
    constrain an object's height/sides and shrink the visual-hull over-estimate.
    The underside (object rests on the board) is never visible -> a floor on accuracy
    that the learned correction regressor handles."""
    golden = np.pi * (3.0 - np.sqrt(5.0))
    sin_lo = np.sin(np.radians(min_elev_deg))
    eyes = []
    for i in range(n_views):
        sin_el = sin_lo + (1.0 - sin_lo) * (i + 0.5) / n_views
        el = np.arcsin(np.clip(sin_el, -1, 1))
        az = i * golden
        eyes.append(radius * np.array([np.cos(az) * np.cos(el),
                                       np.sin(az) * np.cos(el),
                                       np.sin(el)]))
    return eyes


def _convex_mask(pts2d, h, w):
    hull = cv2.convexHull(pts2d.astype(np.float32))
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, hull.astype(np.int32), 1)
    return m.astype(bool)


def cube_views(side, K, w, h, eyes):
    """Silhouette of a cube (convex) = convex hull of its 8 projected vertices."""
    s = side / 2.0
    verts = np.array([[sx, sy, sz] for sx in (-s, s) for sy in (-s, s) for sz in (-s, s)])
    views = []
    for eye in eyes:
        R, t = look_at(eye)
        Xc = verts @ R.T + t
        uvw = Xc @ K.T
        px = uvw[:, :2] / uvw[:, 2:3]
        views.append(View(K=K, R=R, t=t, mask=_convex_mask(px, h, w)))
    return views


def sphere_views(radius, K, w, h, eyes):
    """Silhouette of a sphere = filled circle (perspective radius ~ f*r/z)."""
    views = []
    for eye in eyes:
        R, t = look_at(eye)
        c = R @ np.zeros(3) + t            # sphere centre in camera coords (origin)
        z = c[2]
        u = K[0, 0] * c[0] / z + K[0, 2]
        v = K[1, 1] * c[1] / z + K[1, 2]
        r_px = K[0, 0] * radius / z
        m = np.zeros((h, w), np.uint8)
        cv2.circle(m, (int(round(u)), int(round(v))), int(round(r_px)), 1, -1)
        views.append(View(K=K, R=R, t=t, mask=m.astype(bool)))
    return views


def run():
    K, w, h = intrinsics()
    print(f"{'shape':7s} {'views':>5s} {'voxel_mm':>8s} {'V_true_cm3':>11s} "
          f"{'V_hull_cm3':>11s} {'err_%':>7s}")
    print("-" * 56)
    # Cube: 2 cm side -> 8.0 cm^3
    side = 0.02
    v_true_cube = (side ** 3) * 1e6
    for n in (6, 9, 12, 24, 48):
        for vox in (0.0005, 0.00025):
            eyes = camera_positions(n)
            views = cube_views(side, K, w, h, eyes)
            b = side * 0.7
            v_hull, _, _ = estimate_volume(views, [-b, -b, -b], [b, b, b], vox)
            err = 100.0 * (v_hull - v_true_cube) / v_true_cube
            print(f"{'cube':7s} {n:5d} {vox*1e3:8.3f} {v_true_cube:11.3f} "
                  f"{v_hull:11.3f} {err:+7.1f}")
    # Sphere: r = 1 cm -> 4.18879 cm^3
    r = 0.01
    v_true_sph = (4.0 / 3.0 * np.pi * r ** 3) * 1e6
    for n in (12, 24, 48):
        eyes = camera_positions(n)
        views = sphere_views(r, K, w, h, eyes)
        b = r * 1.4
        v_hull, _, _ = estimate_volume(views, [-b, -b, -b], [b, b, b], 0.00025)
        err = 100.0 * (v_hull - v_true_sph) / v_true_sph
        print(f"{'sphere':7s} {n:5d} {0.25:8.3f} {v_true_sph:11.3f} "
              f"{v_hull:11.3f} {err:+7.1f}")
    print("\nExpect: error shrinks with more views; residual +error is the visual-hull "
          "over-estimate (convex shapes converge to truth, limited by voxel size).")


if __name__ == "__main__":
    run()
