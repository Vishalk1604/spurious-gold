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


from src.carving.space_carving import (View, VoxelGrid, carve, estimate_volume,
                                       view_geometry, orient_above)
from src.charuco import (BoardSpec, get_detector, detect_board, estimate_pose_cm,
                         fov_intrinsics, make_board_cm, calibrate_focal,
                         common_image_size, intrinsics_for_size)
from src.density import KARAT_DENSITY, assess, nearest_karat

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


def _seg_real_ckpt_path():
    # real-data segmentation model (board-crop, fine-tuned on the 12 real objects); used by
    # the phone-capture path. Falls back to the synthetic model if it hasn't been trained.
    return _first_existing(os.path.join(ROOT, "runs", "seg_real", "best.pt"))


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
        self.model_real = None            # board-crop model for the phone-capture path
        self.size_real = 768
        self.crop_frac = 0.60
        self.seg_real_source = None
        self.real_test_iou = None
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

        # real-data board-crop segmentation model (phone-capture path)
        real_path = _seg_real_ckpt_path()
        if real_path is not None:
            rck = torch.load(real_path, map_location="cpu", weights_only=False)
            enc = rck.get("encoder", "mit_b2")
            self.size_real = int(rck.get("size", 768))
            self.crop_frac = float(rck.get("crop_frac", 0.60))
            self.real_test_iou = rck.get("test_iou")
            mr = smp.Unet(encoder_name=enc, encoder_weights=None, in_channels=3, classes=1)
            mr.load_state_dict(rck["model"])
            mr.eval()
            self.model_real = mr.to(self.device)
            self.seg_real_source = os.path.relpath(real_path, ROOT)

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

    def board_box(self, cc):
        """(cx, cy, side) crop centred on the board from detected ChArUco corners — the
        exact box the real model was trained on (src/segmentation/train_real.board_box)."""
        if cc is None or len(cc) < 4:
            return None
        p = np.asarray(cc, np.float32).reshape(-1, 2)
        c = p.mean(0)
        span = float((p.max(0) - p.min(0)).max())
        return float(c[0]), float(c[1]), max(span * self.crop_frac, 64.0)

    def segment_board(self, bgr, box):
        """Segment via the REAL board-crop model: the object is ~7% of a 4K frame, so we crop
        the board region (keeps 4K detail), run the model at its native size, and paste the
        mask back into full-frame pixel coords (carving uses the full-frame K + pose).
        Falls back to the full-frame synthetic model if the real model isn't loaded."""
        import torch
        if self.model_real is None or box is None:
            return self.segment(bgr)
        h, w = bgr.shape[:2]
        cx, cy, side = box
        S = int(round(side))
        crop = cv2.getRectSubPix(bgr, (S, S), (cx, cy))
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rz = cv2.resize(rgb, (self.size_real, self.size_real), interpolation=cv2.INTER_AREA)
        x = ((rz - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
        x = torch.from_numpy(np.ascontiguousarray(x)).float().to(self.device)
        with torch.no_grad():
            if self.device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = self.model_real(x)
            else:
                logits = self.model_real(x)
            prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
        prob = cv2.resize(prob, (S, S), interpolation=cv2.INTER_LINEAR)
        mask_crop = prob > 0.5
        full = np.zeros((h, w), dtype=bool)
        x0 = int(round(cx - (S - 1) / 2.0)); y0 = int(round(cy - (S - 1) / 2.0))
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(w, x0 + S), min(h, y0 + S)
        if dx1 > dx0 and dy1 > dy0:
            full[dy0:dy1, dx0:dx1] = mask_crop[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
        return full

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


def _display_mesh_payload(views, images, center_xy, v_target, coarse_grid, v_hull,
                          target_span=120, min_voxel=0.015):
    """The 3D viewer's surface: height-capped (no ghost above coins/bars), smoothed,
    scaled so it encloses the volume the screen REPORTS (the corrected volume), and coloured
    from the capture photos (src/recon/display_mesh.py). Display only: the number still
    comes from the coarse hull + correction regressor. Returns None so the caller can fall
    back to the plain smooth hull (no CUDA/trimesh, a collapsed strict hull, any error)."""
    try:
        from scipy import ndimage
        from src.recon.display_mesh import build_display, mesh_payload
        occ = coarse_grid.occupied
        if not occ.any() or len(images) != len(views):
            return None
        occ3 = occ.reshape(coarse_grid.dims)                   # object size from the largest
        lab, nc = ndimage.label(occ3)                          # blob (ignore board-edge strays)
        if nc > 1:
            sizes = ndimage.sum(np.ones_like(lab), lab, index=range(1, nc + 1))
            occ3 = lab == (int(np.argmax(sizes)) + 1)
        pts = coarse_grid.centers[occ3.ravel()]
        span = float((pts.max(0) - pts.min(0)).max()) + coarse_grid.voxel_size
        voxel = max(min_voxel, span / target_span)
        out = build_display(views, images, center_xy, v_target=v_target, voxel=voxel,
                            v_hull_ref=v_hull)
        if out is None:
            return None
        m, col, info = out
        return mesh_payload(m, col, kind="display", volume_matched=bool(v_target),
                            volume_cm3=round(float(m.volume), 4), **info)
    except Exception as e:  # noqa: BLE001 - the viewer must never break the verdict
        print(f"[display mesh] falling back to smooth hull: {e!r}", flush=True)
        return None


def _hull_mesh_payload(views, coarse_grid, allow_miss=1, target_span=150, max_tri=20000):
    """A SMOOTH surface mesh of the carved hull for the 3D viewer (display only — the
    calibrated volume still comes from the coarse grid). Steps: find the object's tight
    bbox from the coarse hull's LARGEST connected component (ignoring stray board-edge
    voxels), RE-CARVE just that box at fine resolution, keep the largest component (drops
    floating specks), marching-cubes, then Taubin-smooth. Returns centred verts+faces (cm)."""
    try:
        occ = coarse_grid.occupied
        if not occ.any():
            return None
        from scipy import ndimage
        occ3c = occ.reshape(coarse_grid.dims)                  # robust bbox = largest blob,
        lab, nc = ndimage.label(occ3c)                         # so strays don't inflate it
        if nc > 1:
            sizes = ndimage.sum(np.ones_like(lab), lab, index=range(1, nc + 1))
            occ3c = lab == (int(np.argmax(sizes)) + 1)
        pts = coarse_grid.centers[occ3c.ravel()]
        lo, hi = pts.min(0) - 0.15, pts.max(0) + 0.15          # tight bbox + margin (cm)
        fine_voxel = max(0.012, float((hi - lo).max()) / target_span)
        fine = VoxelGrid(lo, hi, fine_voxel)
        carve(fine, views, allow_miss=allow_miss)
        occ3 = fine.occupied.reshape(fine.dims)
        if int(occ3.sum()) < 16:
            return None
        lab, n = ndimage.label(occ3)                           # keep the largest blob only
        if n > 1:
            sizes = ndimage.sum(np.ones_like(lab), lab, index=range(1, n + 1))
            occ3 = lab == (int(np.argmax(sizes)) + 1)
        from skimage import measure
        vol = np.pad(occ3.astype(np.float32), 1)
        verts, faces, _n, _v = measure.marching_cubes(vol, level=0.5)
        origin = fine.bounds_min + 0.5 * fine.voxel_size
        verts = (verts - 1.0) * fine.voxel_size + origin       # voxel index -> world cm
        try:
            import trimesh
            m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            trimesh.smoothing.filter_taubin(m, iterations=14)
            if len(m.faces) > max_tri:
                m = m.simplify_quadric_decimation(max_tri)
            verts, faces = np.asarray(m.vertices, float), np.asarray(m.faces, int)
        except Exception:
            pass
        verts = verts - verts.mean(0)
        return {"vertices": [[round(float(x), 4) for x in v] for v in verts],
                "faces": [[int(i) for i in f] for f in faces],
                "n_tri": int(len(faces)), "voxel": round(float(fine_voxel), 4)}
    except Exception:
        return None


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


def _apply_density(result, v_true, abstain, weight_g, declared_karat, vol_rel_err=0.07):
    """Attach a density verdict + a karat estimate. Given a weight we ALWAYS compute the
    density and the karat it points to (`nearest_karat`); with a declared karat we also give
    the PASS/SUSPICIOUS/FAIL screen and flag a karat mismatch, and with NO karat we report the
    estimated karat. vol_rel_err = 1-sigma volume uncertainty for the band (phone path passes
    its measured real error so genuine gold isn't false-flagged; see CAPTURE_VOL_REL_ERR)."""
    if abstain or not weight_g or not v_true or float(v_true) <= 0:
        return result
    w, vt = float(weight_g), float(v_true)
    rho = w / vt
    est_k, est_note = nearest_karat(rho)
    if declared_karat in KARAT_DENSITY:
        v = assess(w, vt, declared_karat, vol_rel_err=vol_rel_err)
        d = {"weight_g": w, "declared_karat": declared_karat,
             "measured_density": round(v.measured_density, 3),
             "density_low": round(v.density_low, 3), "density_high": round(v.density_high, 3),
             "expected_low": v.expected_low, "expected_high": v.expected_high,
             "status": v.status, "message": v.message,
             "estimated_karat": est_k, "karat_note": est_note}
        # the wide screening band can PASS a wrong declared karat; the point density is the
        # real karat tell, so flag whenever it sits outside the DECLARED band.
        lo, hi = KARAT_DENSITY[declared_karat]
        if not (lo <= rho <= hi):
            if est_k and est_k != declared_karat:
                d["karat_mismatch"] = (f"Measured density {rho:.1f} g/cm³ matches {est_k}, "
                                       f"not the declared {declared_karat}.")
            elif est_k is None:
                d["karat_mismatch"] = f"Measured density {rho:.1f} g/cm³ — {est_note}."
        result["density"] = d
    else:                                              # no karat declared -> estimate it
        band = 0.15
        result["density"] = {
            "weight_g": w, "measured_density": round(rho, 3),
            "density_low": round(w / (vt * (1 + band)), 3),
            "density_high": round(w / (vt * (1 - band)), 3),
            "status": "KARAT_ESTIMATE", "estimated_karat": est_k, "karat_note": est_note,
            "message": ("No karat entered — from its density this piece is " + est_note +
                        (". Enter the declared karat for a genuine/fake verdict." if est_k else "."))}
    return result


# --- board-relative capture (phone/jig): poses recovered from ChArUco per image ---
# Object rests near the board CENTRE; each view's camera pose comes from the printed
# board (no cameras.json). Validated end-to-end in src/capture_selfcheck.py. The bounds,
# voxel and allow_miss here MUST match src/synth/gen_capture_data.py (the regressor is
# re-fit for exactly this carving config).
CAPTURE_HALF_XY_CM = 4.0     # object must sit within +/- this of the board centre
CAPTURE_HEIGHT_CM = 5.0      # and below this height
CAPTURE_VOXEL = 0.04         # matches gen_capture_data.py
# 1-sigma volume error of the freehand phone path, measured by leave-one-real-object-out on
# the 12 real objects (src/regressor/train_real_regressor + src/validate_real). The density
# gate uses this to widen the band so genuine gold passes; at this accuracy the gate is a
# screening tool that flags gross plated/hollow fakes, not a karat assay (see plan.md).
CAPTURE_VOL_REL_ERR = 0.25
CAPTURE_ALLOW_MISS = 1       # tolerate the single worst view per voxel: real seg masks are
                             # ~0.92 IoU, so strict AND across 7 views erodes the hull whenever
                             # one view under-segments. allow_miss=1 cuts that variance. Must
                             # match gen_capture_data.py's ALLOW_MISS.


def run_images_charuco(pipe, image_paths, weight_g=None, declared_karat=None,
                       spec=None, K=None, dist=None, hfov_deg=65.0, min_corners=6,
                       K_size=None):
    """Full pipeline on a set of phone photos, each showing the ChArUco board with the
    item resting at its centre. Returns predicted volume + density + per-image
    diagnostics (so the app can tell the user which shots to retake). Photos may differ in
    size. K_size: the (w, h) that a provided K belongs to; default, the most common size."""
    spec = spec or BoardSpec()
    detector = get_detector(spec)
    cxy = make_board_cm(spec).getChessboardCorners()[:, :2].mean(axis=0)  # board centre, cm

    # pass 1: detect the board in every photo (+ gather corners to calibrate the focal)
    dets, diag = [], []
    for path in image_paths:
        name = os.path.basename(path)
        bgr = _read_image(path)
        if bgr is None:
            diag.append({"image": name, "ok": False, "reason": "unreadable file format"})
            continue
        h, w = bgr.shape[:2]
        cc, ci = detect_board(detector, bgr)
        n_corners = 0 if ci is None else int(len(ci))
        if n_corners < min_corners:
            diag.append({"image": name, "ok": False, "corners": n_corners,
                         "reason": "board not detected — get the whole board in frame"})
            continue
        dets.append({"name": name, "bgr": bgr, "cc": cc, "ci": ci, "size": (w, h)})
    size = common_image_size([d["size"] for d in dets]) if dets else None
    if K is not None and K_size:
        size = tuple(K_size)

    # recover the phone's real focal from its own board views (a guessed FOV collapses the
    # hull); fall back to the FOV guess only if calibration is unavailable / implausible
    calib = None
    if K is None and len(dets) >= 4 and size is not None:
        calib = calibrate_focal(spec, [(d["cc"], d["ci"]) for d in dets], size,
                                sizes=[d["size"] for d in dets])
    if K is not None:
        Ki, di, focal_src = K, dist, "provided"
    elif calib is not None:
        Ki, di, _rms = calib; focal_src = "board_calibrated"
    else:
        Ki, di = fov_intrinsics(size[0], size[1], hfov_deg) if size else (None, None)
        focal_src = "fov_guess"

    # pass 2: pose each view, segment via the board-crop model, collect silhouettes
    views, view_imgs, thumbs = [], [], []
    for d in dets:
        Kv = intrinsics_for_size(Ki, size, d["size"])
        pose = estimate_pose_cm(spec, d["cc"], d["ci"], Kv, di)
        n_corners = int(len(d["ci"]))
        if pose is None:
            diag.append({"image": d["name"], "ok": False, "corners": n_corners,
                         "reason": "pose could not be recovered from the board"})
            continue
        R, t, _ = pose
        mask = pipe.segment_board(d["bgr"], pipe.board_box(d["cc"]))   # board-crop real model
        mpx = int(mask.sum())
        if len(thumbs) < 12:
            thumbs.append({"image": d["name"], "corners": n_corners, "mask_px": mpx,
                           "thumb": _png_thumb_b64(mask)})
        if mpx == 0:
            diag.append({"image": d["name"], "ok": False, "corners": n_corners,
                         "reason": "object not segmented — better lighting / contrast"})
            continue
        views.append(View(K=Kv, R=R, t=t, mask=mask))
        view_imgs.append(d["bgr"])
        diag.append({"image": d["name"], "ok": True, "corners": n_corners, "mask_px": mpx})

    hfov_used = float(np.degrees(2 * np.arctan((size[0] / 2.0) / Ki[0, 0]))) if size and Ki is not None else None
    result = {
        "n_images": len(image_paths), "n_views_used": len(views),
        "calibrated": K is not None, "focal_source": focal_src,
        "hfov_deg": round(hfov_used, 1) if hfov_used else None,
        "diagnostics": diag, "masks": thumbs,
        "seg_source": pipe.seg_real_source or pipe.seg_source,
        "reg_source": pipe.reg_capture_source,
    }
    if len(views) < 3:
        result["error"] = ("Need >=3 clear views (board fully visible + object segmented). "
                           "Retake the flagged shots.")
        return result

    # resolve the planar-board pose flip (cameras recovered below the board) so the hull
    # lands inside the z>=0 carving volume instead of collapsing
    views, cxy = orient_above(views, (cxy[0], cxy[1]))
    bmin = [cxy[0] - CAPTURE_HALF_XY_CM, cxy[1] - CAPTURE_HALF_XY_CM, 0.0]
    bmax = [cxy[0] + CAPTURE_HALF_XY_CM, cxy[1] + CAPTURE_HALF_XY_CM, CAPTURE_HEIGHT_CM]
    v_hull, desc, grid = estimate_volume(views, bmin, bmax, CAPTURE_VOXEL, allow_miss=CAPTURE_ALLOW_MISS)
    geom = view_geometry(views, center_xy=(cxy[0], cxy[1]))
    desc.update(geom)                      # regressor adapts to the actual view geometry
    # coverage check (freehand): warn when the capture can't constrain the hull well
    coverage = []
    if geom["max_elev_deg"] < 55:
        coverage.append("Add one shot from (nearly) straight above — no high view found.")
    if geom["azim_gap_deg"] > 150:
        coverage.append("Views are one-sided — add 1-2 shots from the opposite side.")
    result["view_geometry"] = {k: round(v, 1) for k, v in geom.items()}
    if coverage:
        result["coverage_warnings"] = coverage
    v_true, abstain = pipe.correct(desc, reg=pipe.reg_capture)
    result["v_hull_cm3"] = round(float(v_hull), 4)
    result["low_confidence"] = bool(abstain)
    result["predicted_volume_cm3"] = None if abstain else round(float(v_true), 4)
    if not abstain and v_true:
        # geometry a future eddy-current conductivity module needs: the coil response depends
        # on the piece's cross-section + thickness (vs skin depth), so our 3D shape supplies
        # the correction to turn a raw reading into true conductivity -> karat / tungsten check.
        bz = max(float(desc.get("bbox_z_cm", 0.1)), 0.05)
        result["geometry"] = {
            "mean_cross_section_cm2": round(float(v_true) / bz, 3),   # volume / height
            "min_thickness_cm": round(min(float(desc.get("bbox_z_cm", 9)),
                                          float(desc.get("bbox_horiz_min_cm", 9))), 3),
            "footprint_cm": round(float(desc.get("bbox_horiz_max_cm", 0)), 3),
            "for": "eddy-current conductivity correction (roadmap)"}
    result["hull"] = _hull_payload(grid)
    # 3D viewer surface: photo-coloured and volume-matched when possible, else plain smooth
    result["hull_mesh"] = (_display_mesh_payload(views, view_imgs, (cxy[0], cxy[1]),
                                                 None if abstain else v_true, grid, v_hull)
                           or _hull_mesh_payload(views, grid))
    _apply_density(result, v_true, abstain, weight_g, declared_karat,
                   vol_rel_err=CAPTURE_VOL_REL_ERR)
    return result
