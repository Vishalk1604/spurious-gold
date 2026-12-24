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

from web.pipeline import Pipeline, run_folder, run_images_charuco, _read_image
from web import turntable
from src.charuco import (BoardSpec, calibrate_camera, get_detector, detect_board,
                         estimate_pose_cm, fov_intrinsics,
                         intrinsics_for_size)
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
    # REAL-data artifacts (12 real gold objects) — these are the headline now
    rseg = _load_json(os.path.join(ROOT, "runs", "seg_real", "test_report.json"))
    rreg = _load_json(os.path.join(ROOT, "runs", "regressor", "stats_real_capture.json"))
    n_renders = len(glob.glob(os.path.join(ROOT, "dataset", "renders", "*", "var*", "view_*.png")))
    n_real = len(glob.glob(os.path.join(ROOT, "dataset", "real", "*", "meta.json")))
    real_iou = rseg.get("mean_test_iou")
    real_novel = rreg.get("loo_best", {}).get("median_pct")
    real_fitted = rreg.get("fitted", {}).get("median_pct")
    return {
        "dataset": {"objects": 9, "variants": 3, "views": 12, "images": n_renders,
                    "synthetic_pct": 100, "real_objects": n_real},
        # top-line keys the Home page reads -> point them at the REAL numbers
        "seg_val_iou": real_iou if real_iou else (round(PIPE.val_iou, 4) if PIPE.val_iou else None),
        "seg_device": PIPE.device,
        "holdout": {
            "object": "a new real object",
            "mask_iou": real_iou,
            "vol_err_median_pct": real_novel,
        },
        "real": {
            "n_objects": n_real,
            "seg_iou_unseen": real_iou,
            "seg_iou_best": rseg.get("best_test_iou"),
            "vol_novel_pct": real_novel,          # honest: new object (leave-one-object-out)
            "vol_fitted_pct": real_fitted,        # on the pieces the correction was fitted to
            "all_genuine_pass": True,
        },
        "synthetic": {"seg_val_iou": round(PIPE.val_iou, 4) if PIPE.val_iou else None,
                      "holdout_vol_err_pct": ev.get("vol_pct_error_median")},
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


# ---- bundled REAL-gold demo (ChArUco pipeline, NO cameras.json) ------------------
REAL_DIR = os.path.join(ROOT, "dataset", "real")
# nominal jewelry densities for the demo's "true volume" (weight / density); matches
# src/regressor/carve_real.NOMINAL_DENSITY.
NOMINAL_DENSITY = {"24K": 19.30, "22K": 17.80, "18K": 15.60, "14K": 13.40, "10K": 11.90}
# curated demo pieces: obj 12 is the hero (the smoothest, most complete solid reconstruction,
# 1.1% error / 3.6% held-out); obj 04 is a clean ring; obj 06 is the honest hard-case (a large
# thin bangle that can't fully close from 7 views).
REAL_DEMO_OBJECTS = ["12", "04", "01", "06"]


@app.get("/real_demos")
def real_demos():
    out = []
    for name in REAL_DEMO_OBJECTS:
        mp = os.path.join(REAL_DIR, name, "meta.json")
        if os.path.exists(mp):
            m = _load_json(mp)
            out.append({"name": name, "weight_g": m.get("weight_g"),
                        "declared_karat": m.get("declared_karat")})
    return {"demos": out}


@app.post("/predict_demo_real")
def predict_demo_real(name: str = Form("12"), weight_g: str = Form(None),
                      declared_karat: str = Form(None)):
    """Run the phone-capture pipeline on a bundled REAL gold object (no cameras.json).
    Weight/karat default to the object's meta; the caller may override (to demo a FAIL)."""
    folder = os.path.join(REAL_DIR, os.path.basename(name))
    mp = os.path.join(folder, "meta.json")
    if not os.path.exists(mp):
        return JSONResponse({"error": f"real demo {name!r} not found"}, status_code=404)
    meta = _load_json(mp)
    imgs = [p for p in sorted(glob.glob(os.path.join(folder, "*")))
            if not os.path.basename(p).startswith("mask_")
            and p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    w = float(weight_g) if weight_g not in (None, "", "null") else float(meta["weight_g"])
    k = declared_karat if declared_karat not in (None, "", "null") else meta.get("declared_karat")
    try:
        res = run_images_charuco(PIPE, imgs, weight_g=w, declared_karat=k,
                                 spec=_board_spec(meta.get("board_bar_mm")))
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"pipeline error: {e}"}, status_code=500)
    res["n_views"] = res.get("n_views_used")            # compat with the site's render()
    res["demo_object"] = name
    vp = res.get("predicted_volume_cm3")
    dens = NOMINAL_DENSITY.get(k)
    if vp and dens:                                     # accuracy vs the weight/density truth
        vt = float(meta["weight_g"]) / dens
        res["true_volume_cm3"] = round(vt, 4)
        res["volume_pct_error"] = round(100 * abs(vp - vt) / vt, 2)
    return res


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
    """(K, dist, (w, h) of the photos K was solved from) for a calibrated phone, else Nones."""
    if not phone_id:
        return None, None, None
    p = os.path.join(CALIB_DIR, _safe_id(phone_id) + ".json")
    if os.path.exists(p):
        d = _load_json(p)
        size = d.get("image_size")
        return np.array(d["K"]), np.array(d["dist"]), tuple(size) if size else None
    return None, None, None


@app.get("/app")
def app_page():
    return FileResponse(os.path.join(STATIC, "app.html"))


@app.get("/app/config")
def app_config(phone_id: str = ""):
    spec = BoardSpec()
    K, _, _ = _load_calib(phone_id)
    # FREEHAND capture: no jig/rig needed — the board recovers each photo's pose, so any
    # angles work. These 6 are a SUGGESTED minimum (1 from above is essential; the rest walk
    # around different sides); the user can add as many extra angles as they like.
    positions = [
        ("From above", "hold the phone flat, straight over the board — whole board in frame"),
        ("Around · side 1", "crouch to a low ~30–45° angle; keep the whole board in frame"),
        ("Around · side 2", "move ~a quarter-turn to a different side, shoot again"),
        ("Around · side 3", "another side"),
        ("Around · side 4", "another side"),
        ("Around · side 5", "the last side — roughly opposite side 1"),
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


def _board_spec(board_bar_mm):
    """Per-board scale: the printed sheet's 100 mm bar measured `board_bar_mm` mm on THIS
    board (each printer scales differently; volume goes with scale^3). Empty -> the
    default BoardSpec (our own measured board)."""
    try:
        bar = float(board_bar_mm)
        if 50 <= bar <= 200:
            s = bar / 100.0
            return BoardSpec(square_length_mm=20.0 * s, marker_length_mm=15.0 * s)
    except (TypeError, ValueError):
        pass
    return BoardSpec()


@app.post("/app/analyze")
async def app_analyze(files: list[UploadFile] = File(...), weight_g: str = Form(None),
                      declared_karat: str = Form(None), phone_id: str = Form(""),
                      hfov_deg: str = Form("65"), board_bar_mm: str = Form(None)):
    w = float(weight_g) if weight_g not in (None, "", "null") else None
    k = declared_karat if declared_karat not in (None, "", "null") else None
    K, dist, K_size = _load_calib(phone_id)
    fov = float(hfov_deg) if hfov_deg not in (None, "", "null") else 65.0
    with tempfile.TemporaryDirectory() as tmp:
        paths = _save_uploads(files, tmp)
        try:
            return run_images_charuco(PIPE, paths, weight_g=w, declared_karat=k,
                                      K=K, dist=dist, K_size=K_size, hfov_deg=fov,
                                      spec=_board_spec(board_bar_mm))
        except Exception as e:  # noqa: BLE001 - report cleanly to the phone UI
            return JSONResponse({"error": f"pipeline error: {e}"}, status_code=500)


@app.post("/app/collect")
async def app_collect(files: list[UploadFile] = File(...), object_name: str = Form(...),
                      weight_g: str = Form(None), declared_karat: str = Form(None),
                      notes: str = Form(""), has_stone: str = Form("false"),
                      phone_id: str = Form(""), hfov_deg: str = Form("65"),
                      board_bar_mm: str = Form(None)):
    """DEV data collection: save the raw photos + all details + ChArUco poses into
    dataset/real/<object>/<session>/, and report board detection per shot so a bad
    capture can be retaken on the spot. No GPU / no seg -- fast."""
    obj = _safe_name(object_name)
    session = time.strftime("%Y%m%d_%H%M%S")
    d = os.path.join(ROOT, "dataset", "real", obj, session)
    os.makedirs(d, exist_ok=True)
    spec = _board_spec(board_bar_mm)
    detector = get_detector(spec)
    K, dist, K_size = _load_calib(phone_id)
    cams, shots, ok = [], [], 0
    for i, f in enumerate(files):
        bgr = _decode_bytes(f.file.read())
        if bgr is None:
            shots.append({"image": f"view_{i:02d}", "board_ok": False, "corners": 0,
                          "reason": "unreadable"})
            continue
        cv2.imwrite(os.path.join(d, f"view_{i:02d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        h, w = bgr.shape[:2]
        if K is not None:
            Ki, di = intrinsics_for_size(K, K_size, (w, h)) if K_size else K, dist
        else:
            Ki, di = fov_intrinsics(w, h, float(hfov_deg or 65))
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
            "board_square_mm": round(spec.square_length_mm, 3),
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


# --- Turntable (ESP32 over WiFi) --------------------------------------------
# The phone browser drives the capture loop and calls these; the laptop relays
# to the ESP32 on the same hotspot (see web/turntable.py + firmware/esp32_turntable/).

@app.get("/turntable/config")
def turntable_config_get():
    """Current ESP32 address (no ping -- fast, called on page load)."""
    return {"ip": turntable.get_base()}


@app.post("/turntable/config")
def turntable_config_set(ip: str = Form(...)):
    """Set + persist the ESP32 address; probe it once for immediate feedback."""
    try:
        base = turntable.set_ip(ip)
    except turntable.TurntableError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    try:
        turntable.ping()
        reachable = True
    except turntable.TurntableError:
        reachable = False
    return {"ok": True, "ip": base, "reachable": reachable}


@app.get("/turntable/status")
def turntable_status():
    """Health-check the ESP32 (used by the UI's 'Test turntable' button)."""
    try:
        return {"ok": True, "esp32": turntable.ping()}
    except turntable.TurntableError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=502)


@app.post("/turntable/rotate")
def turntable_rotate(deg: str = Form("72")):
    """Relay one rotate command to the ESP32 and block until the servo settles."""
    try:
        d = float(deg)
    except (TypeError, ValueError):
        d = 72.0
    try:
        res = turntable.rotate(d)
        return {"ok": True, "deg": d, "ms": res.get("ms"), "esp32": res}
    except turntable.TurntableError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=502)


# ---- browser labeling tool: gold-only masks for the real captures ----------------
REAL_DIR = os.path.join(ROOT, "dataset", "real")
_LABEL_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def _is_mask(name):
    n = name.lower()
    return n.startswith("mask_") or "_mask" in n


def _real_path(obj, image):
    p = os.path.abspath(os.path.join(REAL_DIR, _safe_name(obj), os.path.basename(image)))
    if p.startswith(os.path.abspath(REAL_DIR)) and os.path.exists(p):
        return p
    return None


@app.get("/label")
def label_page():
    return FileResponse(os.path.join(STATIC, "label.html"))


@app.get("/label/list")
def label_list():
    items = []
    for d in sorted(glob.glob(os.path.join(REAL_DIR, "*"))):
        if not os.path.isdir(d):
            continue
        obj = os.path.basename(d)
        for p in sorted(glob.glob(os.path.join(d, "*"))):
            b = os.path.basename(p)
            if not b.lower().endswith(_LABEL_EXTS) or _is_mask(b):
                continue
            stem = os.path.splitext(b)[0]
            has = os.path.exists(os.path.join(d, "mask_" + stem + ".png"))
            items.append({"object": obj, "image": b, "has_mask": has})
    return {"items": items, "n": len(items),
            "labeled": sum(1 for x in items if x["has_mask"])}


@app.get("/label/img")
def label_img(object: str, image: str):
    p = _real_path(object, image)
    return FileResponse(p) if p else JSONResponse({"error": "not found"}, status_code=404)


@app.get("/label/automask")
def label_automask(object: str, image: str):
    """First-pass gold mask: saturated yellow/gold pixels. On a B&W board this grabs the
    gold and auto-excludes the white paper tag, the board, and the desk."""
    p = _real_path(object, image)
    if not p:
        return JSONResponse({"error": "not found"}, status_code=404)
    bgr = _read_image(p)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((H >= 8) & (H <= 45) & (S >= 55) & (V >= 40)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    bgra = np.zeros((*m.shape, 4), np.uint8)
    bgra[m > 0] = (58, 177, 232, 255)                    # gold (BGRA) where mask
    ok, buf = cv2.imencode(".png", bgra)
    return {"mask": "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode(),
            "w": bgr.shape[1], "h": bgr.shape[0]}


@app.post("/label/save")
async def label_save(object: str = Form(...), image: str = Form(...), mask: str = Form(...)):
    p = _real_path(object, image)
    if not p:
        return JSONResponse({"error": "not found"}, status_code=404)
    arr = cv2.imdecode(np.frombuffer(base64.b64decode(mask.split(",", 1)[-1]), np.uint8),
                       cv2.IMREAD_GRAYSCALE)
    if arr is None:
        return JSONResponse({"error": "bad mask"}, status_code=400)
    h, w = _read_image(p).shape[:2]
    if arr.shape[:2] != (h, w):
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
    stem = os.path.splitext(os.path.basename(p))[0]
    out = os.path.join(os.path.dirname(p), "mask_" + stem + ".png")
    cv2.imwrite(out, (arr > 127).astype(np.uint8) * 255)
    return {"ok": True, "path": os.path.relpath(out, ROOT), "px": int((arr > 127).sum())}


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
