"""Metric checks with known answers: a printed board gives back the camera, and carving
gives back the volume."""
import cv2
import numpy as np
import pytest

from src.carving.space_carving import View, estimate_volume, orient_above, view_geometry
from src.charuco import (BoardSpec, detect_board, estimate_pose_cm, fov_intrinsics,
                         get_detector, make_board_cm)


def look_at(eye, target):
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    up = np.array([0.0, 1.0, 0.0]) if abs(z[2]) > 0.95 else np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return R, -R @ eye


def sphere_views(radius=1.0, dist=30.0, size=480):
    """Exact silhouettes of a sphere resting on z=0, from a nadir view and two rings."""
    K, _ = fov_intrinsics(size, size, 12.0)
    c = np.array([0.0, 0.0, radius])
    ray = np.stack(np.meshgrid(np.arange(size), np.arange(size)), -1).reshape(-1, 2)
    ray = np.c_[ray, np.ones(len(ray))] @ np.linalg.inv(K).T
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    views = []
    for el, az in [(90, 0)] + [(e, a + off) for e, off in ((45, 0), (20, 45)) for a in range(0, 360, 90)]:
        e, a = np.radians([el, az])
        eye = c + dist * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        R, t = look_at(eye, c)
        cc = R @ c + t
        off_axis = np.linalg.norm(cc - (ray @ cc)[:, None] * ray, axis=1)
        views.append(View(K=K, R=R, t=t, mask=(off_axis <= radius).reshape(size, size)))
    return views


def test_sphere_hull_contains_the_sphere_and_is_close():
    v, desc, _ = estimate_volume(sphere_views(), [-1.5, -1.5, 0], [1.5, 1.5, 3], 0.05)
    true = 4 / 3 * np.pi
    assert true * 0.99 < v < true * 1.20
    assert desc["bbox_z_cm"] == pytest.approx(2.0, abs=0.35)


def test_more_views_never_grow_the_hull():
    views = sphere_views()
    few = estimate_volume(views[:5], [-1.5, -1.5, 0], [1.5, 1.5, 3], 0.05)[0]
    every = estimate_volume(views, [-1.5, -1.5, 0], [1.5, 1.5, 3], 0.05)[0]
    assert every <= few


def test_empty_hull_does_not_crash():
    views = sphere_views()
    for v in views:
        v.mask[:] = False
    assert estimate_volume(views, [-1, -1, 0], [1, 1, 2], 0.1)[0] == 0.0


def test_flipped_board_pose_is_turned_upright():
    F = np.diag([1.0, -1.0, -1.0])
    views = sphere_views()
    below = [View(K=v.K, R=v.R @ F, t=v.t, mask=v.mask) for v in views]
    fixed, _ = orient_above(below, (0.0, 0.0))
    assert all((-v.R.T @ v.t)[2] > 0 for v in fixed)
    assert view_geometry(fixed)["max_elev_deg"] == pytest.approx(90, abs=0.5)


def test_board_photo_gives_back_the_camera_height_in_cm():
    spec = BoardSpec()
    px_per_cm = 60
    w = int(round(spec.squares_x * spec.square_length_mm / 10 * px_per_cm))
    h = int(round(spec.squares_y * spec.square_length_mm / 10 * px_per_cm))
    img = np.full((h + 200, w + 200), 255, np.uint8)
    img[100:100 + h, 100:100 + w] = make_board_cm(spec).generateImage((w, h))
    K, dist = fov_intrinsics(w + 200, h + 200, 60.0)
    corners, ids = detect_board(get_detector(spec), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    assert len(ids) == (spec.squares_x - 1) * (spec.squares_y - 1)
    _, t, _ = estimate_pose_cm(spec, corners, ids, K, dist)
    assert t[2] == pytest.approx(K[0, 0] / px_per_cm, rel=0.01)
