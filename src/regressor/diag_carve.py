"""Diagnose WHY the real visual hull collapses for small objects.

For each object: calibrate the focal from its board views, then for every photo cast a
ray through the gold-mask centroid and triangulate the 3D point where those rays meet.
Reports:
  center(x,y,z)  -- where the object actually sits, in board cm (board centre = cxy)
  off_cm         -- horizontal distance of that point from the board centre
  conv_cm        -- how tightly the centroid rays converge (mean point-to-ray dist);
                    small = poses mutually consistent, large = carving will collapse
  cam_dist       -- mean camera distance to the object (cm)
This tells us if the failure is placement (off-centre) or pose precision (conv large).
"""
from __future__ import annotations

import glob
import json
import os

import cv2
import numpy as np

from src.charuco import (BoardSpec, get_detector, detect_board, estimate_pose_cm,
                         fov_intrinsics, make_board_cm)
from src.regressor.carve_real import _calibrate_focal, _load_mask
from web.pipeline import _read_image
from src.paths import ROOT

REAL = f"{ROOT}/dataset/real"
MIN_CORNERS = 6


def triangulate(origins, dirs):
    """Least-squares point closest to a set of rays o+s*d (d unit). Returns (p, mean_dist)."""
    A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d in zip(origins, dirs):
        P = np.eye(3) - np.outer(d, d)
        A += P; b += P @ o
    p = np.linalg.lstsq(A, b, rcond=None)[0]
    dists = [np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (p - o)) for o, d in zip(origins, dirs)]
    return p, float(np.mean(dists))


def diag_object(folder, meta, hfov_mode="calib"):
    bar = float(meta.get("board_bar_mm") or 100.0)
    spec = BoardSpec(square_length_mm=20.0 * bar / 100.0, marker_length_mm=15.0 * bar / 100.0)
    detector = get_detector(spec)
    board_cm = make_board_cm(spec)
    cxy = board_cm.getChessboardCorners()[:, :2].mean(axis=0)

    dets, objp, imgp, size = [], [], [], None
    for img_path in sorted(glob.glob(os.path.join(folder, "*.jpg"))):
        base = os.path.basename(img_path)
        if base.startswith("mask_"):
            continue
        bgr = _read_image(img_path)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]; size = (w, h)
        cc, ci = detect_board(detector, bgr)
        if ci is None or len(ci) < MIN_CORNERS:
            continue
        op, ip = board_cm.matchImagePoints(cc, ci)
        if op is None or len(op) < MIN_CORNERS:
            continue
        objp.append(op.reshape(-1, 3).astype(np.float32))
        imgp.append(ip.reshape(-1, 2).astype(np.float32))
        dets.append((img_path, base, cc, ci, (h, w)))
    if len(dets) < 3:
        return None

    K0, _ = fov_intrinsics(size[0], size[1], 65.0)
    if hfov_mode == "calib":
        try:
            K, dist, rms = _calibrate_focal(objp, imgp, size, K0)
        except cv2.error:
            K, dist, rms = K0, np.zeros((1, 5)), None
    else:
        K, dist, rms = K0, np.zeros((1, 5)), None
    hfov = float(np.degrees(2 * np.arctan((size[0] / 2.0) / K[0, 0])))
    Kinv = np.linalg.inv(K)

    origins, dirs, cam_dists, elevs = [], [], [], []
    for img_path, base, cc, ci, (h, w) in dets:
        pose = estimate_pose_cm(spec, cc, ci, K, dist)
        if pose is None:
            continue
        R, t, _ = pose
        stem = os.path.splitext(base)[0]
        mask = _load_mask(os.path.join(folder, f"mask_{stem}.png"), (h, w))
        if mask is None or not mask.any():
            continue
        ys, xs = np.nonzero(mask)
        u, v = float(xs.mean()), float(ys.mean())
        ray_cam = Kinv @ np.array([u, v, 1.0]); ray_cam /= np.linalg.norm(ray_cam)
        d_world = R.T @ ray_cam; d_world /= np.linalg.norm(d_world)
        C = -R.T @ t
        origins.append(C); dirs.append(d_world)
        cam_dists.append(np.linalg.norm(C - np.array([cxy[0], cxy[1], 0.5])))
        elevs.append(np.degrees(np.arctan2(C[2], np.hypot(C[0] - cxy[0], C[1] - cxy[1]))))
    if len(origins) < 3:
        return None
    p, conv = triangulate(origins, dirs)
    off = float(np.hypot(p[0] - cxy[0], p[1] - cxy[1]))
    return {"obj": meta["object"], "hfov": hfov, "rms": rms, "p": p, "cxy": cxy,
            "off": off, "conv": conv, "cam_dist": float(np.mean(cam_dists)),
            "elev": (float(min(elevs)), float(max(elevs))), "n": len(origins)}


def main():
    for mode in ("fixed65", "calib"):
        print(f"\n=== hfov mode: {mode} ===")
        print(f"{'obj':>4} {'hfov':>5} {'rms':>5} {'center(x,y,z)cm':>22} "
              f"{'off':>5} {'conv':>6} {'camd':>6} {'elev_range':>14}")
        for folder in sorted(glob.glob(os.path.join(REAL, "*"))):
            mp = os.path.join(folder, "meta.json")
            if not os.path.isdir(folder) or not os.path.exists(mp):
                continue
            d = diag_object(folder, json.load(open(mp)), hfov_mode=mode)
            if d is None:
                continue
            rms = f"{d['rms']:.2f}" if d["rms"] is not None else "  --"
            p = d["p"]
            print(f"{d['obj']:>4} {d['hfov']:5.1f} {rms:>5} "
                  f"({p[0]:6.2f},{p[1]:6.2f},{p[2]:6.2f}) "
                  f"{d['off']:5.2f} {d['conv']:6.3f} {d['cam_dist']:6.1f} "
                  f"{d['elev'][0]:5.1f}..{d['elev'][1]:5.1f}  (cxy {d['cxy'][0]:.1f},{d['cxy'][1]:.1f})")


if __name__ == "__main__":
    main()
