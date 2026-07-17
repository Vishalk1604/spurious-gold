"""FastAPI backend for the Spurious-Gold demo.

Serves a single-page UI at http://localhost:8000 and a /predict endpoint that
accepts an uploaded set of calibrated views (+ cameras.json [+ meta/truth.json])
and returns predicted volume, accuracy vs truth, and a density verdict.

Launch:
    .venv\\Scripts\\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import base64
import glob
import io
import json
import os
import tempfile
import time
import zipfile

import cv2
import numpy as np

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from web.pipeline import Pipeline, run_folder, run_images_charuco
from src.charuco import (BoardSpec, calibrate_camera, get_detector, detect_board,
                         estimate_pose_cm, fov_intrinsics)
from src.density import KARAT_DENSITY


def _decode_bytes(data):
    """Bytes -> BGR, with a Pillow(+HEIF) fallback for iPhone/Android .heic."""
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is not None:
        return arr
    try:
        from PIL import Image, ImageOps
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _safe_name(s):
    s = "".join(c if (c.isalnum() or c in "-_ ") else "_" for c in (s or "")).strip().replace(" ", "_")
    return s[:60] or "object"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

app = FastAPI(title="Spurious-Gold demo")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
PIPE = Pipeline()


@app.on_event("startup")
def _startup():
    PIPE.load()
    print(f"[startup] seg={PIPE.seg_source} (val_iou={PIPE.val_iou}) "
          f"reg={PIPE.reg_source} device={PIPE.device}")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/health")
def health():
    return {"ok": PIPE.model is not None, "seg": PIPE.seg_source,
            "reg": PIPE.reg_source, "device": PIPE.device, "val_iou": PIPE.val_iou}


def _load_json(path):
    try:
        return json.load(open(path))
    except Exception:
        return {}


@app.get("/metrics")
def metrics():
    """Real numbers for the Home page: dataset size, seg IoU, honest holdout,
    regressor LOO -- read live from the run artifacts."""
    ev = _load_json(os.path.join(ROOT, "runs", "eval_pipeline_v2.json"))
    rg = _load_json(os.path.join(ROOT, "runs", "regressor", "stats.json"))
    loo = rg.get("loo_all12", {})
    n_renders = len(glob.glob(os.path.join(ROOT, "dataset", "renders", "*", "var*", "view_*.png")))
    n_jobs = len(glob.glob(os.path.join(ROOT, "dataset", "renders", "*", "var*", "meta.json")))
    return {
        "dataset": {"objects": 9, "variants": 3, "views": 12,
                    "jobs": n_jobs, "images": n_renders, "synthetic_pct": 100},
        "seg_val_iou": round(PIPE.val_iou, 4) if PIPE.val_iou else None,
        "seg_device": PIPE.device,
        "holdout": {
            "object": ev.get("held_out_object"),
            "mask_iou": ev.get("mask_iou_mean"),
            "vol_err_median_pct": ev.get("vol_pct_error_median"),
            "vol_err_max_pct": ev.get("vol_pct_error_max"),
        },
        "regressor": {
            "loo_median_pct": loo.get("median_pct"),
            "cold_start_pct": rg.get("proc_only_to_ue_all12", {}).get("median_pct"),
            "n_synth": rg.get("config", {}).get("n_synth"),
            "n_real": rg.get("config", {}).get("n_ue"),
        },
        "baseline_v1": {"seg_val_iou": 0.950, "vol_err_pct": 12.6},
        "density": ev.get("density_separation"),
    }


def _thumb_b64(img, side, is_mask=False):
    h, w = img.shape[:2]
    s = side / max(h, w)
    rz = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                    interpolation=cv2.INTER_AREA)
    ext, mime = (".png", "image/png") if is_mask else (".jpg", "image/jpeg")
    ok, buf = cv2.imencode(ext, rz, [] if is_mask else [cv2.IMWRITE_JPEG_QUALITY, 82])
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode()


GALLERY_OBJECTS = ["GoldItem", "Ornamental_Ring", "Obj_Mesh", "Key_STL",
                   "Upload_5996235", "Upload_4617313"]


@app.get("/gallery")
def gallery():
    """A few real UE renders + their ground-truth silhouettes, for the Home page."""
    items = []
    renders = os.path.join(ROOT, "dataset", "renders")
    for obj in GALLERY_OBJECTS:
        d = os.path.join(renders, obj, "var0")
        cams_path = os.path.join(d, "cameras.json")
        if not os.path.exists(cams_path):
            continue
        cams = _load_json(cams_path)
        best = None
        for e in cams:                       # pick the view with the largest silhouette
            mpath = os.path.join(d, os.path.basename(e.get("mask", "")))
            vpath = os.path.join(d, os.path.basename(e.get("image", "")))
            if not (os.path.exists(mpath) and os.path.exists(vpath)):
                continue
            m = cv2.imread(mpath, 0)
            if m is None:
                continue
            area = int((m > 127).sum())
            if area > 0 and (best is None or area > best[0]):
                best = (area, vpath, mpath)
        if best is None:
            continue
        _, vpath, mpath = best
        rgb = cv2.imread(vpath, cv2.IMREAD_COLOR)
        mask = cv2.imread(mpath, 0)
        meta = _load_json(os.path.join(d, "meta.json"))
        items.append({
            "object": obj.replace("_", " "),
            "volume_cm3": meta.get("volume_cm3"),
            "rgb": _thumb_b64(rgb, 320),
            "mask": _thumb_b64((mask > 127).astype("uint8") * 255, 320, is_mask=True),
        })
    return {"items": items}


DEMO_DIR = os.path.join(ROOT, "demo")


@app.get("/demos")
def demos():
    if not os.path.isdir(DEMO_DIR):
        return {"demos": []}
    names = [d for d in sorted(os.listdir(DEMO_DIR))
             if os.path.exists(os.path.join(DEMO_DIR, d, "cameras.json"))]
    return {"demos": names}


@app.post("/predict_demo")
def predict_demo(name: str = Form(...), weight_g: str = Form(None),
                 declared_karat: str = Form(None)):
    folder = os.path.join(DEMO_DIR, os.path.basename(name))
    if not os.path.exists(os.path.join(folder, "cameras.json")):
        return JSONResponse({"error": f"demo {name!r} not found"}, status_code=404)
    w = float(weight_g) if weight_g not in (None, "", "null") else None
    k = declared_karat if declared_karat not in (None, "", "null") else None
    try:
        return run_folder(PIPE, folder, weight_g=w, declared_karat=k)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


def _materialize(files, tmp):
    """Write uploaded files into tmp/, unzipping any .zip. Returns the folder
    that actually contains cameras.json (handles a single wrapping subdir)."""
    for f in files:
        name = os.path.basename(f.filename or "")
        if not name:
            continue
        data = f.file.read()
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(__import__("io").BytesIO(data)) as z:
                z.extractall(tmp)
        else:
            with open(os.path.join(tmp, name), "wb") as out:
                out.write(data)
    # find the dir containing cameras.json
    for dirpath, _dirs, fnames in os.walk(tmp):
        if "cameras.json" in fnames:
            return dirpath
    return tmp


# ---- phone/jig PWA: board-relative capture (poses from ChArUco per image) --------
CALIB_DIR = os.path.join(ROOT, "calib")


def _safe_id(pid):
    return "".join(c for c in (pid or "") if c.isalnum() or c in "-_")[:40] or "default"


def _load_calib(phone_id):
    if not phone_id:
        return None, None
    p = os.path.join(CALIB_DIR, _safe_id(phone_id) + ".json")
    if os.path.exists(p):
        d = _load_json(p)
        return np.array(d["K"]), np.array(d["dist"])
    return None, None


@app.get("/app")
def app_page():
    return FileResponse(os.path.join(STATIC, "app.html"))


@app.get("/app/config")
def app_config(phone_id: str = ""):
    spec = BoardSpec()
    K, _ = _load_calib(phone_id)
    # Suggested positions (rig_study.py: 5 shots on a single ~45 deg ring + 1 top-down
    # matches the old 9-view accuracy; the top-down is essential; 5 side shots > 4 or 6
    # because an odd count avoids symmetry aliasing on flat/rectangular pieces).
    positions = [
        ("Top-down", "straight above — essential, board filling the frame"),
        ("Ring 1 @45°", "~45° down, then rotate the turntable to each mark"),
        ("Ring 2 @45°", "next turntable stop (~72°)"),
        ("Ring 3 @45°", "next turntable stop (~144°)"),
        ("Ring 4 @45°", "next turntable stop (~216°)"),
        ("Ring 5 @45°", "next turntable stop (~288°)"),
    ]
    return {"board": {"squares_x": spec.squares_x, "squares_y": spec.squares_y,
                      "square_mm": spec.square_length_mm},
            "positions": [{"label": a, "hint": b} for a, b in positions],
            "calibrated": K is not None}


def _save_uploads(files, tmp):
    paths = []
    for i, f in enumerate(files):
        data = f.file.read()
        name = os.path.basename(f.filename or f"img_{i}.jpg") or f"img_{i}.jpg"
        fp = os.path.join(tmp, f"{i:02d}_{name}")
        with open(fp, "wb") as out:
            out.write(data)
        paths.append(fp)
    return paths


@app.post("/app/analyze")
async def app_analyze(files: list[UploadFile] = File(...), weight_g: str = Form(None),
                      declared_karat: str = Form(None), phone_id: str = Form(""),
                      hfov_deg: str = Form("65")):
    w = float(weight_g) if weight_g not in (None, "", "null") else None
    k = declared_karat if declared_karat not in (None, "", "null") else None
    K, dist = _load_calib(phone_id)
    fov = float(hfov_deg) if hfov_deg not in (None, "", "null") else 65.0
    with tempfile.TemporaryDirectory() as tmp:
        paths = _save_uploads(files, tmp)
        try:
            return run_images_charuco(PIPE, paths, weight_g=w, declared_karat=k,
                                      K=K, dist=dist, hfov_deg=fov)
        except Exception as e:  # noqa: BLE001 - report cleanly to the phone UI
            return JSONResponse({"error": f"pipeline error: {e}"}, status_code=500)


@app.post("/app/collect")
async def app_collect(files: list[UploadFile] = File(...), object_name: str = Form(...),
                      weight_g: str = Form(None), declared_karat: str = Form(None),
                      notes: str = Form(""), has_stone: str = Form("false"),
                      phone_id: str = Form(""), hfov_deg: str = Form("65")):
    """DEV data collection: save the raw photos + all details + ChArUco poses into
    dataset/real/<object>/<session>/, and report board detection per shot so a bad
    capture can be retaken on the spot. No GPU / no seg -- fast."""
    obj = _safe_name(object_name)
    session = time.strftime("%Y%m%d_%H%M%S")
    d = os.path.join(ROOT, "dataset", "real", obj, session)
    os.makedirs(d, exist_ok=True)
    spec = BoardSpec()
    detector = get_detector(spec)
    K, dist = _load_calib(phone_id)
    cams, shots, ok = [], [], 0
    for i, f in enumerate(files):
        bgr = _decode_bytes(f.file.read())
        if bgr is None:
            shots.append({"image": f"view_{i:02d}", "board_ok": False, "corners": 0,
                          "reason": "unreadable"})
            continue
        cv2.imwrite(os.path.join(d, f"view_{i:02d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        h, w = bgr.shape[:2]
        Ki, di = (K, dist) if K is not None else fov_intrinsics(w, h, float(hfov_deg or 65))
        cc, ci = detect_board(detector, bgr)
        ncor = 0 if ci is None else int(len(ci))
        pose = estimate_pose_cm(spec, cc, ci, Ki, di) if ncor >= 6 else None
        e = {"image": f"view_{i:02d}.jpg", "corners": ncor, "image_size": [w, h],
             "calibrated": K is not None}
        if pose is not None:
            R, t, _ = pose
            e.update({"K": Ki.tolist(), "R": R.tolist(), "t": t.tolist()})
            ok += 1
        cams.append(e)
        shots.append({"image": f"view_{i:02d}.jpg", "board_ok": pose is not None,
                      "corners": ncor, "reason": None if pose is not None else "board not detected"})
    json.dump(cams, open(os.path.join(d, "cameras.json"), "w"), indent=1)

    w_g = float(weight_g) if weight_g not in (None, "", "null") else None
    kar = declared_karat if declared_karat not in (None, "", "null") else None
    stone = str(has_stone).lower() in ("true", "1", "on", "yes")
    vol = dens_mid = None
    if kar in KARAT_DENSITY:
        dens_mid = round(sum(KARAT_DENSITY[kar]) / 2, 3)
        # A stone-set piece has GROSS weight (metal + stone), so weight/gold-density is
        # NOT a valid gold volume label -> leave it null so training auto-excludes it.
        if w_g and not stone:
            vol = round(w_g / dens_mid, 4)      # clean-gold volume label from weight + karat
    meta = {"object": object_name, "session": session, "weight_g": w_g,
            "declared_karat": kar, "notes": notes, "has_stone": stone,
            "weight_is_gross": stone,           # gross = includes stone; not a clean gold label
            "clean_gold_label": (vol is not None),  # usable as a volume/density training example?
            "use_for": (["segmentation", "stone_subtraction"] if stone
                        else ["segmentation", "volume_regressor", "density"]),
            "n_views": len(files), "board_ok_count": ok,
            "volume_cm3_from_weight": vol, "density_mid_gpcm3": dens_mid,
            "phone_id": _safe_id(phone_id), "timestamp": session}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=2)
    return {"saved": os.path.relpath(d, ROOT).replace("\\", "/"), "n": len(files),
            "board_ok": ok, "shots": shots, "volume_from_weight": vol,
            "object": object_name, "weight_g": w_g, "karat": kar}


@app.post("/app/calibrate")
async def app_calibrate(files: list[UploadFile] = File(...), phone_id: str = Form(...)):
    imgs, size = [], None
    for f in files:
        arr = _decode_bytes(f.file.read())
        if arr is not None:
            imgs.append(arr)
            size = (arr.shape[1], arr.shape[0])
    try:
        K, dist, rms = calibrate_camera(BoardSpec(), imgs, size)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": str(e)}, status_code=400)
    os.makedirs(CALIB_DIR, exist_ok=True)
    pid = _safe_id(phone_id)
    json.dump({"K": K.tolist(), "dist": dist.tolist(), "image_size": size,
               "rms": float(rms)}, open(os.path.join(CALIB_DIR, pid + ".json"), "w"))
    return {"ok": True, "rms": round(float(rms), 3), "n_used": len(imgs),
            "phone_id": pid, "image_size": size}


@app.post("/predict")
async def predict(files: list[UploadFile] = File(...),
                  weight_g: str = Form(None),
                  declared_karat: str = Form(None)):
    w = float(weight_g) if weight_g not in (None, "", "null") else None
    k = declared_karat if declared_karat not in (None, "", "null") else None
    with tempfile.TemporaryDirectory() as tmp:
        folder = _materialize(files, tmp)
        try:
            result = run_folder(PIPE, folder, weight_g=w, declared_karat=k)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
    return result
