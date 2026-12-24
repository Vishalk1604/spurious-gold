"""Load a real capture (dataset/real/<id>) as calibrated views for reconstruction experiments.

Same geometry path as deploy (web.pipeline.run_images_charuco) and src.regressor.carve_real:
detect the ChArUco board -> calibrate the focal from the capture's own board views -> pose
every photo (board frame, cm) -> resolve the planar pose flip. Silhouettes come from either
the hand-labelled masks (mask_<stem>.png, ideal) or the real board-crop seg model (deploy).

Poses and seg masks are cached under runs/recon_cache/ so experiments re-run in seconds.
Paths are repo-relative.
"""
from __future__ import annotations

import dataclasses
import glob
import json
import os

import cv2
import numpy as np

from src.carving.space_carving import View, orient_above
from src.charuco import (BoardSpec, calibrate_focal, common_image_size, detect_board,
                         estimate_pose_cm, intrinsics_for_size,
                         fov_intrinsics, get_detector, make_board_cm)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REAL = os.path.join(REPO, "dataset", "real")
CACHE = os.path.join(REPO, "runs", "recon_cache")
MIN_CORNERS = 6

# Nominal densities used for the TRUE-volume label (same table as carve_real.py).
NOMINAL_DENSITY = {"24K": 19.30, "22K": 17.80, "18K": 15.60, "14K": 13.40, "10K": 11.90}


@dataclasses.dataclass
class Capture:
    obj: str
    views: list            # list[View], full-frame masks
    names: list            # image file names, aligned with views
    paths: list            # image paths, aligned with views
    center_xy: tuple       # board centre (cm) in the (possibly flipped) world frame
    v_true: float          # weight / nominal density, cm^3
    meta: dict
    hfov: float
    mask_source: str

    def image(self, i):
        from web.pipeline import _read_image
        return _read_image(self.paths[i])


def object_ids():
    return sorted(d for d in os.listdir(REAL)
                  if os.path.exists(os.path.join(REAL, d, "meta.json")))


def _image_paths(folder):
    out = []
    for p in sorted(glob.glob(os.path.join(folder, "*"))):
        b = os.path.basename(p)
        if b.startswith("mask_") or b.endswith(".json"):
            continue
        if b.lower().endswith((".jpg", ".jpeg", ".png", ".heic")):
            out.append(p)
    return out


def _spec_for(meta):
    bar = float(meta.get("board_bar_mm") or 100.0)
    return BoardSpec(square_length_mm=20.0 * bar / 100.0, marker_length_mm=15.0 * bar / 100.0)


def _poses(obj, folder, meta):
    """(dist, {name: (R, t, K, (w, h))}, hfov) -- cached as JSON."""
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, f"{obj}_poses_v2.json")          # v2: each photo has its own size and K
    if os.path.exists(cp):
        c = json.load(open(cp))
        return (np.array(c["dist"]),
                {k: (np.array(v["R"]), np.array(v["t"]), np.array(v["K"]), tuple(v["size"]))
                 for k, v in c["poses"].items()}, c["hfov"])
    from web.pipeline import _read_image
    spec = _spec_for(meta)
    det = get_detector(spec)
    dets = []
    for p in _image_paths(folder):
        bgr = _read_image(p)
        if bgr is None:
            continue
        cc, ci = detect_board(det, bgr)
        if ci is None or len(ci) < MIN_CORNERS:
            continue
        dets.append((os.path.basename(p), cc, ci, (bgr.shape[1], bgr.shape[0])))
    sizes = [d[3] for d in dets]
    size = common_image_size(sizes)
    calib = calibrate_focal(spec, [(cc, ci) for _, cc, ci, _ in dets], size, sizes=sizes)
    if calib is not None:
        K, dist, _ = calib
    else:
        K, dist = fov_intrinsics(size[0], size[1], 65.0)
    poses = {}
    for name, cc, ci, sz in dets:
        Kv = intrinsics_for_size(K, size, sz)
        pose = estimate_pose_cm(spec, cc, ci, Kv, dist)
        if pose is not None:
            poses[name] = (pose[0], pose[1], Kv, sz)
    hfov = float(np.degrees(2 * np.arctan((size[0] / 2.0) / K[0, 0])))
    json.dump({"dist": np.asarray(dist).tolist(), "hfov": hfov,
               "poses": {k: {"R": R.tolist(), "t": t.tolist(), "K": Kv.tolist(), "size": list(sz)}
                         for k, (R, t, Kv, sz) in poses.items()}},
              open(cp, "w"))
    return np.asarray(dist), poses, hfov


def _hand_mask(folder, name, hw):
    stem = os.path.splitext(name)[0]
    m = cv2.imread(os.path.join(folder, f"mask_{stem}.png"), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.shape != hw:
        m = cv2.resize(m, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
    return m > 127


_PIPE = None


def _seg_mask(obj, folder, name, meta):
    """Deploy-matched mask from the real board-crop seg model (cached as PNG)."""
    global _PIPE
    d = os.path.join(CACHE, "seg", obj)
    os.makedirs(d, exist_ok=True)
    cp = os.path.join(d, f"mask_{os.path.splitext(name)[0]}.png")
    if os.path.exists(cp):
        return cv2.imread(cp, cv2.IMREAD_GRAYSCALE) > 127
    from web.pipeline import Pipeline, _read_image
    if _PIPE is None:
        _PIPE = Pipeline().load()
    bgr = _read_image(os.path.join(folder, name))
    cc, _ = detect_board(get_detector(_spec_for(meta)), bgr)
    m = _PIPE.segment_board(bgr, _PIPE.board_box(cc))
    cv2.imwrite(cp, (m.astype(np.uint8) * 255))
    return m


def load_capture(obj, masks="hand"):
    folder = os.path.join(REAL, obj)
    meta = json.load(open(os.path.join(folder, "meta.json")))
    dist, poses, hfov = _poses(obj, folder, meta)
    if np.abs(dist).sum() > 0:           # carving assumes an undistorted pinhole
        raise ValueError(f"{obj}: non-zero distortion not supported here")
    views, names, paths = [], [], []
    for p in _image_paths(folder):
        name = os.path.basename(p)
        if name not in poses:
            continue
        m = _hand_mask(folder, name, poses[name][3][::-1]) if masks == "hand" else _seg_mask(obj, folder, name, meta)
        if m is None or not m.any():
            continue
        R, t, K, _ = poses[name]
        views.append(View(K=K, R=R, t=t, mask=m))
        names.append(name)
        paths.append(p)
    spec = _spec_for(meta)
    cxy = make_board_cm(spec).getChessboardCorners()[:, :2].mean(axis=0)
    views, cxy = orient_above(views, (float(cxy[0]), float(cxy[1])))
    v_true = float(meta["weight_g"]) / NOMINAL_DENSITY[meta["declared_karat"]]
    return Capture(obj=obj, views=views, names=names, paths=paths, center_xy=cxy,
                   v_true=v_true, meta=meta, hfov=hfov, mask_source=masks)
