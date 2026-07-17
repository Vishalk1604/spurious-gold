"""In-process inference pipeline for the Spurious-Gold demo website.

Given a folder (or uploaded set) of calibrated views + cameras.json (+ optional
truth.json / meta.json + weight/karat), run the full pipeline:

    RGB views --seg--> masks --space carve--> V_hull + descriptors
              --correction regressor--> V_true --density--> verdict

Loads the segmentation checkpoint and the correction regressor ONCE at import
(see `Pipeline.load`). Prefers the v2 runs if present, else falls back to the
v1 baseline checkpoints so the site works before v2 training completes.
"""
from __future__ import annotations

import base64
import io
import json
import os

import cv2
import numpy as np

try:                                    # let OpenCV read iPhone/Android HEIC/HEIF photos
    import pillow_heif
    pillow_heif.register_heif_opener()
    _HEIF = True
except Exception:
    _HEIF = False


def _read_image(path):
    """Decode a photo to BGR. Falls back to Pillow (+HEIF) when OpenCV can't read the
    format (e.g. iPhone/Android .heic), so phone captures don't come back 'unreadable'."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:
        from PIL import Image, ImageOps
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


from src.carving.space_carving import View, estimate_volume
from src.charuco import (BoardSpec, get_detector, detect_board, estimate_pose_cm,
                         fov_intrinsics, make_board_cm)
from src.density import KARAT_DENSITY, assess

# ---- config mirrored from the training/eval code -------------------------
VOXEL = 0.03            # cm  (matches src/carving/validate_ue.py)
ALLOW_MISS = 1
BOUNDS_MIN = [-3, -3, 0]
BOUNDS_MAX = [3, 3, 3]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
# feature list is read from the saved regressor at runtime (self.reg["features"]);
# this constant is kept only for reference/back-compat.
REG_FEATURES = ["v_hull_cm3", "bbox_z_cm", "bbox_horiz_min_cm", "bbox_horiz_max_cm",
                "flatness", "aspect_long", "fill_ratio", "n_views"]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def _seg_ckpt_path():
    return _first_existing(os.path.join(ROOT, "runs", "seg", "best.pt"),
                           os.path.join(ROOT, "runs", "seg_v1", "best.pt"))


def _reg_path():
    return _first_existing(os.path.join(ROOT, "runs", "regressor", "correction.joblib"),
                           os.path.join(ROOT, "runs", "regressor_v1", "correction.joblib"))


def _reg_capture_path():
    # regressor re-fit for the phone-capture geometry (run_images_charuco); falls back to
    # the render regressor if the capture one hasn't been trained yet.
    return os.path.join(ROOT, "runs", "regressor", "correction_capture.joblib")


class Pipeline:
    """Holds the loaded seg model + correction regressor."""

    def __init__(self):
        self.model = None
        self.device = "cpu"
        self.size = 512
        self.seg_source = None
        self.reg = None
        self.reg_source = None
        self.reg_capture = None
        self.reg_capture_source = None
        self.val_iou = None

    def load(self):
        import torch
        import segmentation_models_pytorch as smp
        import joblib

        seg_path = _seg_ckpt_path()
        if seg_path is None:
            raise RuntimeError("no segmentation checkpoint under runs/seg[_v1]/best.pt")
        ckpt = torch.load(seg_path, map_location="cpu", weights_only=False)
        encoder = ckpt.get("encoder", "mit_b2")
        self.size = int(ckpt.get("size", 512))
        self.val_iou = ckpt.get("val_iou")
        model = smp.Unet(encoder_name=encoder, encoder_weights=None,
                         in_channels=3, classes=1)
        model.load_state_dict(ckpt["model"])
        model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device)
        self.seg_source = os.path.relpath(seg_path, ROOT)

        reg_path = _reg_path()
        if reg_path is None:
            raise RuntimeError("no correction regressor under runs/regressor[_v1]/")
        self.reg = joblib.load(reg_path)
        self.reg_source = os.path.relpath(reg_path, ROOT)

        cap = _reg_capture_path()
        if os.path.exists(cap):
            self.reg_capture = joblib.load(cap)
            self.reg_capture_source = os.path.relpath(cap, ROOT)
        else:                                   # not trained yet -> reuse render regressor
            self.reg_capture = self.reg
            self.reg_capture_source = self.reg_source
        return self

    # ---- segmentation -----------------------------------------------------
    def _preprocess(self, bgr):
        import torch
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rz = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = rz.astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(x).permute(2, 0, 1)[None]

    def segment(self, bgr):
        """Return a bool mask at the native (H, W) of the input image."""
        import torch
        h, w = bgr.shape[:2]
        x = self._preprocess(bgr).to(self.device)
        with torch.no_grad():
            if self.device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = self.model(x)
            else:
                logits = self.model(x)
            prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        return prob > 0.5

    # ---- correction regressor --------------------------------------------
    def correct(self, desc, reg=None):
        reg = reg or self.reg
        model = reg["model"]
        feats = reg["features"]
        min_hull = reg.get("min_hull", 0.01)
        v_hull = float(desc.get("v_hull_cm3", 0.0))
        if v_hull < min_hull:
            return None, True          # degenerate hull -> abstain (LOW CONFIDENCE)
        row = np.array([[float(desc.get(f, 0.0)) for f in feats]])
        log_corr = float(model.predict(row)[0])
        return v_hull * float(np.exp(log_corr)), False


def _hull_payload(grid, max_vox=20000):
    """Compact JSON of the carved hull for the web 3D viewer: SURFACE voxels only
    (a voxel with at least one empty face-neighbour), centred at the origin, in cm."""
    occ = grid.occupied
    if not occ.any():
        return None
    o3 = occ.reshape(grid.dims)
    p = np.pad(o3, 1)
    surf3 = o3 & ((~p[:-2, 1:-1, 1:-1]) | (~p[2:, 1:-1, 1:-1]) |
                  (~p[1:-1, :-2, 1:-1]) | (~p[1:-1, 2:, 1:-1]) |
                  (~p[1:-1, 1:-1, :-2]) | (~p[1:-1, 1:-1, 2:]))
    pts = grid.centers[surf3.ravel()]
    pts = pts - pts.mean(axis=0)
    if len(pts) > max_vox:
        pts = pts[np.random.default_rng(0).choice(len(pts), max_vox, replace=False)]
    return {"size": round(float(grid.voxel_size), 4),
            "n_total": int(occ.sum()),
            "centers": [[round(float(v), 3) for v in p] for p in pts]}


def _png_thumb_b64(mask_bool, side=140):
    """Small PNG data URL of a binary mask for the UI."""
    m = (mask_bool.astype(np.uint8) * 255)
    h, w = m.shape
    scale = side / max(h, w)
    thumb = cv2.resize(m, (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", thumb)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def run_folder(pipe: Pipeline, folder: str, weight_g=None, declared_karat=None):
    """Run the full pipeline on a folder holding view_XX.png + cameras.json.

    Optional truth: meta.json/truth.json {volume_cm3, weight_g?, declared_karat?}.
    Returns a JSON-serializable dict.
    """
    cams_path = os.path.join(folder, "cameras.json")
    if not os.path.exists(cams_path):
        raise ValueError("cameras.json not found in the uploaded folder")
    cams = json.load(open(cams_path))

    views, thumbs = [], []
    for e in cams:
        img_path = os.path.join(folder, os.path.basename(e["image"]))
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"missing view image {e['image']}")
        mask = pipe.segment(bgr)
        if len(thumbs) < 12:
            thumbs.append({"image": os.path.basename(e["image"]),
                           "mask_px": int(mask.sum()),
                           "thumb": _png_thumb_b64(mask)})
        if not mask.any():          # occluded/empty seg -> no constraint; drop it
            continue
        views.append(View(K=np.array(e["K"]), R=np.array(e["R"]),
                          t=np.array(e["t"]), mask=mask))

    v_hull, desc, grid = estimate_volume(views, BOUNDS_MIN, BOUNDS_MAX, VOXEL,
                                         allow_miss=ALLOW_MISS)
    v_true, abstain = pipe.correct(desc)

    result = {
        "n_views": len(views),
        "v_hull_cm3": round(float(v_hull), 4),
        "low_confidence": bool(abstain),
        "predicted_volume_cm3": None if abstain else round(float(v_true), 4),
        "masks": thumbs,
        "hull": _hull_payload(grid),
        "seg_source": pipe.seg_source,
        "reg_source": pipe.reg_source,
    }

    # ground truth (optional)
    truth = None
    for name in ("truth.json", "meta.json"):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            truth = json.load(open(p))
            break
    if truth and truth.get("volume_cm3"):
        vt = float(truth["volume_cm3"])
        result["true_volume_cm3"] = round(vt, 4)
        if not abstain:
            result["volume_pct_error"] = round(100 * abs(v_true - vt) / vt, 2)
        if weight_g is None and truth.get("weight_g"):
            weight_g = float(truth["weight_g"])
        if declared_karat is None and truth.get("declared_karat"):
            declared_karat = truth["declared_karat"]

    # density verdict (optional)
    _apply_density(result, v_true, abstain, weight_g, declared_karat)
    return result


def _apply_density(result, v_true, abstain, weight_g, declared_karat):
    """Attach a density verdict to `result` if weight + a known karat are given."""
    if (not abstain) and weight_g and declared_karat in KARAT_DENSITY:
        v = assess(float(weight_g), float(v_true), declared_karat)
        result["density"] = {
            "weight_g": float(weight_g),
            "declared_karat": declared_karat,
            "measured_density": round(v.measured_density, 3),
            "density_low": round(v.density_low, 3),
            "density_high": round(v.density_high, 3),
            "expected_low": v.expected_low,
            "expected_high": v.expected_high,
            "status": v.status,
            "message": v.message,
        }
    return result


# --- board-relative capture (phone/jig): poses recovered from ChArUco per image ---
# Object rests near the board CENTRE; each view's camera pose comes from the printed
# board (no cameras.json). Validated end-to-end in src/capture_selfcheck.py. The bounds,
# voxel and allow_miss here MUST match src/synth/gen_capture_data.py (the regressor is
# re-fit for exactly this carving config).
CAPTURE_HALF_XY_CM = 4.0     # object must sit within +/- this of the board centre
CAPTURE_HEIGHT_CM = 5.0      # and below this height
CAPTURE_VOXEL = 0.04         # matches gen_capture_data.py
CAPTURE_ALLOW_MISS = 0       # strict carving: jig views are clean (empties already dropped),
                             # so no slack -> a much tighter, more-correctable hull


def run_images_charuco(pipe, image_paths, weight_g=None, declared_karat=None,
                       spec=None, K=None, dist=None, hfov_deg=65.0, min_corners=6):
    """Full pipeline on a set of phone photos, each showing the ChArUco board with the
    item resting at its centre. Returns predicted volume + density + per-image
    diagnostics (so the app can tell the user which shots to retake)."""
    spec = spec or BoardSpec()
    detector = get_detector(spec)
    cxy = make_board_cm(spec).getChessboardCorners()[:, :2].mean(axis=0)  # board centre, cm

    views, thumbs, diag = [], [], []
    for path in image_paths:
        name = os.path.basename(path)
        bgr = _read_image(path)
        if bgr is None:
            diag.append({"image": name, "ok": False, "reason": "unreadable file format"})
            continue
        h, w = bgr.shape[:2]
        Ki, di = (K, dist) if K is not None else fov_intrinsics(w, h, hfov_deg)
        cc, ci = detect_board(detector, bgr)
        n_corners = 0 if ci is None else int(len(ci))
        pose = estimate_pose_cm(spec, cc, ci, Ki, di) if n_corners >= min_corners else None
        if pose is None:
            diag.append({"image": name, "ok": False, "corners": n_corners,
                         "reason": "board not detected — get the whole board in frame"})
            continue
        R, t, _ = pose
        mask = pipe.segment(bgr)
        mpx = int(mask.sum())
        if len(thumbs) < 12:
            thumbs.append({"image": name, "corners": n_corners, "mask_px": mpx,
                           "thumb": _png_thumb_b64(mask)})
        if mpx == 0:
            diag.append({"image": name, "ok": False, "corners": n_corners,
                         "reason": "object not segmented — better lighting / contrast"})
            continue
        views.append(View(K=Ki, R=R, t=t, mask=mask))
        diag.append({"image": name, "ok": True, "corners": n_corners, "mask_px": mpx})

    result = {
        "n_images": len(image_paths), "n_views_used": len(views),
        "calibrated": K is not None, "diagnostics": diag, "masks": thumbs,
        "seg_source": pipe.seg_source, "reg_source": pipe.reg_capture_source,
    }
    if len(views) < 3:
        result["error"] = ("Need >=3 clear views (board fully visible + object segmented). "
                           "Retake the flagged shots.")
        return result

    bmin = [cxy[0] - CAPTURE_HALF_XY_CM, cxy[1] - CAPTURE_HALF_XY_CM, 0.0]
    bmax = [cxy[0] + CAPTURE_HALF_XY_CM, cxy[1] + CAPTURE_HALF_XY_CM, CAPTURE_HEIGHT_CM]
    v_hull, desc, grid = estimate_volume(views, bmin, bmax, CAPTURE_VOXEL, allow_miss=CAPTURE_ALLOW_MISS)
    v_true, abstain = pipe.correct(desc, reg=pipe.reg_capture)
    result["v_hull_cm3"] = round(float(v_hull), 4)
    result["low_confidence"] = bool(abstain)
    result["predicted_volume_cm3"] = None if abstain else round(float(v_true), 4)
    result["hull"] = _hull_payload(grid)
    _apply_density(result, v_true, abstain, weight_g, declared_karat)
    return result
