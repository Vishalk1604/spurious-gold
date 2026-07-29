"""Carve the 12 REAL gold objects (dataset/real/01..12) into correction-regressor rows.

For each object we have 6-7 phone photos on the ChArUco board + a hand-drawn gold-only
mask per photo (mask_<stem>.png). For every photo we:
  detect the board -> recover metric camera pose (cm, at the real 121 mm-bar scale)
  -> take the hand mask as the silhouette -> add a View.
Then space-carve (same VOXEL / bounds / allow_miss as the phone deploy path) to get
V_hull + shape descriptors + view geometry, and label the TRUE volume from the physics:

    V_true = weight_g / nominal_density(karat)     (these are genuine gold -> density known)

Writes dataset/regressor/real_gold_hull_data.csv (schema matches capture_hull_data.csv) so
src/regressor/train_capture.py can anchor the correction on real metal.

Run:  python -m src.regressor.carve_real
"""
from __future__ import annotations

import csv
import glob
import json
import os

import cv2
import numpy as np

from src.carving.space_carving import View, estimate_volume, view_geometry, orient_above
from src.charuco import (BoardSpec, get_detector, detect_board, estimate_pose_cm,
                         fov_intrinsics, make_board_cm)
from web.pipeline import (CAPTURE_HALF_XY_CM, CAPTURE_HEIGHT_CM, CAPTURE_VOXEL,
                          CAPTURE_ALLOW_MISS, _read_image)

REAL = "E:/Spurious-Gold/dataset/real"
OUT = "E:/Spurious-Gold/dataset/regressor/real_gold_hull_data.csv"
OUT_HAND = "E:/Spurious-Gold/dataset/regressor/real_gold_hull_hand.csv"
MIN_CORNERS = 6

# Nominal jewelry densities (g/cm^3) for the TRUE-volume label. Genuine gold, so the
# density is set by the karat; ~+/-2% alloy spread is the floor on label accuracy.
NOMINAL_DENSITY = {"24K": 19.30, "22K": 17.80, "18K": 15.60, "14K": 13.40, "10K": 11.90}

COLUMNS = ["aspect_long", "azim_gap_deg", "bbox_horiz_max_cm", "bbox_horiz_min_cm",
           "bbox_x_cm", "bbox_y_cm", "bbox_z_cm", "fill_ratio", "flatness",
           "max_elev_deg", "n_views", "n_voxels", "object", "silhouette_area_mean_px",
           "silhouette_area_std_px", "v_hull_cm3", "v_true_cm3", "voxel_size_cm"]


def _load_mask(path, hw):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.shape != hw:
        m = cv2.resize(m, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
    return m > 127


def _calibrate_focal(objp, imgp, size, K0):
    """Solve ONLY the focal length (fx=fy, principal point fixed at centre, zero
    distortion) from the object's own board views. Guessing the phone FOV was the
    thing collapsing the strict visual hull; the board is a calibration target, so
    we recover the real focal instead. Few params -> stable with 6-7 views."""
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT |
             cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST |
             cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    rms, K, dist, _, _ = cv2.calibrateCamera(objp, imgp, size, K0.copy(),
                                             np.zeros((1, 5)), flags=flags)
    return K, dist, float(rms)


def carve_object(folder, meta, pipe=None):
    """pipe=None -> carve the HAND masks (ideal silhouettes). pipe set -> carve the REAL
    seg-model masks (matches exactly what run_images_charuco produces at deploy)."""
    bar = float(meta.get("board_bar_mm") or 100.0)
    spec = BoardSpec(square_length_mm=20.0 * bar / 100.0,
                     marker_length_mm=15.0 * bar / 100.0)
    detector = get_detector(spec)
    board_cm = make_board_cm(spec)
    cxy = board_cm.getChessboardCorners()[:, :2].mean(axis=0)

    # pass 1: detect the board in every photo + gather points for focal calibration
    dets, objp, imgp, n_imgs, n_board = [], [], [], 0, 0
    size = None
    for img_path in sorted(glob.glob(os.path.join(folder, "*.jpg")) +
                           glob.glob(os.path.join(folder, "*.jpeg")) +
                           glob.glob(os.path.join(folder, "*.png"))):
        base = os.path.basename(img_path)
        if base.startswith("mask_"):
            continue
        n_imgs += 1
        bgr = _read_image(img_path)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        size = (w, h)
        cc, ci = detect_board(detector, bgr)
        if ci is None or len(ci) < MIN_CORNERS:
            continue
        op, ip = board_cm.matchImagePoints(cc, ci)
        if op is None or len(op) < MIN_CORNERS:
            continue
        n_board += 1
        objp.append(op.reshape(-1, 3).astype(np.float32))
        imgp.append(ip.reshape(-1, 2).astype(np.float32))
        dets.append((img_path, base, cc, ci, (h, w)))

    if len(dets) < 3:
        return None, {"n_imgs": n_imgs, "n_board": n_board, "n_mask": 0, "n_views": 0}

    K0, _ = fov_intrinsics(size[0], size[1], 65.0)
    try:
        K, dist, rms = _calibrate_focal(objp, imgp, size, K0)
    except cv2.error:
        K, dist, rms = K0, np.zeros((1, 5)), None
    hfov = float(np.degrees(2 * np.arctan((size[0] / 2.0) / K[0, 0])))

    # pass 2: pose each view with the calibrated focal, take its silhouette (hand mask or
    # the real seg model), carve
    views, n_mask = [], 0
    for img_path, base, cc, ci, (h, w) in dets:
        pose = estimate_pose_cm(spec, cc, ci, K, dist)
        if pose is None:
            continue
        if pipe is not None:
            mask = pipe.segment_board(_read_image(img_path), pipe.board_box(cc))
        else:
            stem = os.path.splitext(base)[0]
            mask = _load_mask(os.path.join(folder, f"mask_{stem}.png"), (h, w))
        if mask is None or not mask.any():
            continue
        n_mask += 1
        R, t, _ = pose
        views.append(View(K=K, R=R, t=t, mask=mask))

    if len(views) < 3:
        return None, {"n_imgs": n_imgs, "n_board": n_board, "n_mask": n_mask,
                      "n_views": len(views)}

    views, cc_xy = orient_above(views, (cxy[0], cxy[1]))   # fix planar-board pose flip
    bmin = [cc_xy[0] - CAPTURE_HALF_XY_CM, cc_xy[1] - CAPTURE_HALF_XY_CM, 0.0]
    bmax = [cc_xy[0] + CAPTURE_HALF_XY_CM, cc_xy[1] + CAPTURE_HALF_XY_CM, CAPTURE_HEIGHT_CM]
    v_hull, desc, _ = estimate_volume(views, bmin, bmax, CAPTURE_VOXEL,
                                      allow_miss=CAPTURE_ALLOW_MISS)
    desc.update(view_geometry(views, center_xy=(cc_xy[0], cc_xy[1])))

    karat = meta["declared_karat"]
    v_true = float(meta["weight_g"]) / NOMINAL_DENSITY[karat]
    row = {c: desc.get(c, 0.0) for c in COLUMNS}
    row["object"] = f"realgold_{meta['object']}"
    row["v_true_cm3"] = v_true
    info = {"n_imgs": n_imgs, "n_board": n_board, "n_mask": n_mask, "n_views": len(views),
            "v_hull": v_hull, "v_true": v_true, "ratio": v_true / max(v_hull, 1e-9),
            "karat": karat, "weight": meta["weight_g"], "hfov": hfov, "rms": rms}
    return row, info


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", action="store_true",
                    help="carve the real seg-model masks (deploy-matched) instead of hand masks")
    args = ap.parse_args()
    pipe = None
    out = OUT_HAND
    if args.seg:
        from web.pipeline import Pipeline
        pipe = Pipeline().load()
        out = OUT
        print(f"carving with SEG model {pipe.seg_real_source} (deploy-matched)")
    else:
        print("carving with HAND masks (ideal silhouettes)")

    rows = []
    print(f"{'obj':>12} {'views':>5} {'hfov':>5} {'rms':>5} "
          f"{'V_hull':>7} {'V_true':>7} {'ratio':>6}  karat")
    for folder in sorted(glob.glob(os.path.join(REAL, "*"))):
        mp = os.path.join(folder, "meta.json")
        if not os.path.isdir(folder) or not os.path.exists(mp):
            continue
        meta = json.load(open(mp))
        row, info = carve_object(folder, meta, pipe=pipe)
        tag = f"realgold_{meta['object']}"
        if row is None:
            print(f"{tag:>12} {info['n_views']:>5}   -- too few views (board {info['n_board']}) --")
            continue
        rows.append(row)
        rms = f"{info['rms']:.2f}" if info["rms"] is not None else "  --"
        print(f"{tag:>12} {info['n_views']:>5} {info['hfov']:5.1f} {rms:>5} "
              f"{info['v_hull']:7.3f} {info['v_true']:7.3f} "
              f"{info['ratio']:6.3f}  {info['karat']}")

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLUMNS)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    print(f"\nwrote {len(rows)} real-gold rows -> {out}")
    if rows:
        rr = [r["v_true_cm3"] for r in rows]
        print(f"V_true range: {min(rr):.3f} - {max(rr):.3f} cm^3")


if __name__ == "__main__":
    main()
