"""Metric checks with known answers: a printed board gives back the camera, and carving
gives back the volume."""
import cv2
import numpy as np
import pytest

from src.carving.space_carving import View, estimate_volume, orient_above, view_geometry
from src.charuco import (BoardSpec, calibrate_focal, common_image_size, detect_board,
                         estimate_pose_cm, fov_intrinsics, get_detector, intrinsics_for_size,
                         make_board_cm)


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


def test_a_photo_of_another_size_keeps_its_camera_distance():
    """Captures 03, 09 and 16 each hold one photo at another resolution."""
    spec = BoardSpec()
    corners = make_board_cm(spec).getChessboardCorners()
    ids = np.arange(len(corners), dtype=np.int32).reshape(-1, 1)
    centre = corners.mean(axis=0)
    ref, small, turned = (3840, 2160), (1280, 720), (2160, 3840)
    K_ref = fov_intrinsics(*ref, 40.0)[0]
    sizes = [ref, ref, small, ref, turned, ref]
    shots = []
    for i, (w, h) in enumerate(sizes):
        el, az = np.radians([40 + 8 * i, 60 * i])
        eye = centre + 30 * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        R, t = look_at(eye, centre)
        K = K_ref * [[max(w, h) / 3840], [max(w, h) / 3840], [1]]
        K[:2, 2] = w / 2, h / 2
        px = (corners @ R.T + t) @ K.T
        shots.append(((px[:, :2] / px[:, 2:]).astype(np.float32).reshape(-1, 1, 2), ids))

    size = common_image_size(sizes)
    assert size == ref
    K, dist, rms = calibrate_focal(spec, shots, size, sizes=sizes)
    assert rms < 0.05 and K[0, 0] == pytest.approx(K_ref[0, 0], rel=1e-3)
    for (cc, ci), s in zip(shots, sizes):
        R, t, _ = estimate_pose_cm(spec, cc, ci, intrinsics_for_size(K, size, s), dist)
        assert np.linalg.norm(-R.T @ t - centre) == pytest.approx(30, rel=2e-3)
