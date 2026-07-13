"""Process a production capture batch (one tool-result file) into the dataset.

The UE driver returns {"obj", "var", "board_z", "rgb": [...], "mask": [...]} where
each view has el, az, fov, cameraLocation, cameraRotation, png_b64. RGB and mask
lists are the same 12 views in the same order.

Output:  E:/Spurious-Gold/dataset/renders/<obj>/var<k>/
  view_XX.png  (1024x1024 RGB)      mask_XX.png (1024x1024, 0/255)
  cameras.json (per-view K, R, t; world = board plane z=0, +z up, cm)
  meta.json    (volume label, units, rig info)

Crop: the editor viewport bakes a small axis gizmo into the bottom-left corner.
We crop a square window with x0 >= GIZMO_PX to exclude it, then resize to 1024.
K is adjusted for the crop + resize.

Usage: python process_captures.py <toolresult.txt> [more.txt ...]
"""
import sys, os, json, base64
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rig
from extract_batch import load_result

ROOT = "E:/Spurious-Gold"
OUT_ROOT = ROOT + "/dataset/renders"
GIZMO_PX = 90          # left columns to always exclude (axis gizmo)
OUT = 1024

# actor label -> assets/<name>.volume.json
VOLUME_FILES = {
    "model_main": "model_main", "GoldItem": "model_main",
    "RingInfinity": "31RingInfinity", "A_16": "A_16", "Model_00": "model_00",
    "Obj_Mesh": "obj", "Ornamental_Ring": "ornamental__ring",
    "Key_STL": "uploads_files_795596_Key+STL",
    "Upload_4617313": "uploads_files_4617313_1",
    "Upload_5996235": "uploads_files_5996235_88",
}


def crop_window(w, h):
    """Square crop that excludes the bottom-left gizmo. Returns x0, y0, side."""
    if w >= h:                      # landscape: crop columns, keep full height
        side = min(h, w - GIZMO_PX)
        x0 = max(GIZMO_PX, (w - side) // 2)
        x0 = min(x0, w - side)
        return x0, 0, side
    side = w                        # portrait: drop bottom rows (gizmo region)
    return 0, 0, side


def adjust_K(fov_deg, w, h, x0, y0, side):
    K = rig.K_from_fov(fov_deg, w, h)
    K = K.copy()
    K[0, 2] -= x0
    K[1, 2] -= y0
    s = OUT / float(side)
    K[:2, :] *= s
    return K


def decode(b64):
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)


def tight_crop(fov, R, t, aim_bf, world_size, w, h):
    """Square crop centred on the projected object, sized to the object's world
    extent -> FOV-AGNOSTIC framing (object fills ~the same fraction of the crop at
    any viewport FOV; higher FOV just means fewer native px on the object). Keeps
    x0 >= GIZMO_PX to exclude the baked axis gizmo. Falls back to crop_window if the
    projection is behind the camera or off-frame."""
    Kn = rig.K_from_fov(fov, w, h)
    uv, depth = rig.project(np.array([aim_bf], dtype=float), R, t, Kn)
    if depth[0] <= 1e-6:
        return crop_window(w, h)
    half = Kn[0, 0] * (world_size * 0.5) / depth[0] * 1.15    # 15% margin
    side = int(min(min(w - GIZMO_PX, h), max(2 * half, 96)))
    cx, cy = float(uv[0, 0]), float(uv[0, 1])
    x0 = int(round(cx - side / 2.0)); y0 = int(round(cy - side / 2.0))
    x0 = max(GIZMO_PX, min(x0, w - side)); y0 = max(0, min(y0, h - side))
    return x0, y0, side


def to_mask(img, x0, y0, side, aim_uv=None):
    """Binarize a mask capture via a GREEN chroma key. The object wears the
    unlit-green M_MaskWhite material under normal lighting; the board (b/w),
    sky (blue) and walls (gray) carry no saturated green, so green-dominance
    cleanly separates the object from ANY background. No lift is used, so the
    mask camera == the RGB camera (pixel-aligned masks)."""
    crop = img[y0:y0 + side, x0:x0 + side].astype(np.int16)
    B, G, R = crop[..., 0], crop[..., 1], crop[..., 2]     # OpenCV BGR
    m = ((G > 90) & (G - R > 40) & (G - B > 40)).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        # keep every green component >=16px (never largest-only: filigree
        # fragments across see-through holes); drop tiny TSR-dither specks
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = [1 + i for i in range(n - 1) if areas[i] >= 16]
        if not keep:
            keep = [1 + int(np.argmax(areas))]
        m = np.isin(lab, keep).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.resize(m * 255, (OUT, OUT), interpolation=cv2.INTER_NEAREST)


def process_file(path):
    d = load_result(path)
    if "jobs" in d:
        return sum(process_job(j) for j in d["jobs"])
    return process_job(d)


def process_job(d):
    obj, var = d["obj"], d["var"]
    board_z = float(d.get("board_z", 5.0))
    out_dir = os.path.join(OUT_ROOT, obj, "var%d" % var)
    os.makedirs(out_dir, exist_ok=True)

    vol = None
    vf = VOLUME_FILES.get(obj)
    if vf:
        vp = os.path.join(ROOT, "assets", vf + ".volume.json")
        if os.path.exists(vp):
            vol = json.load(open(vp))

    entries = []
    n_bad = 0
    aim = d.get("aim")
    # FOV-AGNOSTIC framing: crop each view to a fixed WORLD size around the object,
    # so viewport-FOV drift (50 vs 84 vs 90) no longer changes the object's framing
    # (higher FOV just yields fewer native px). world_size = object max dim x 2.2.
    world_size = None
    if vol and vol.get("bbox_cm"):
        world_size = float(max(vol["bbox_cm"])) * 2.2
    for i, (vr, vm) in enumerate(zip(d["rgb"], d["mask"])):
        img = decode(vr["png_b64"])
        h, w = img.shape[:2]
        loc, rot = vr["cameraLocation"], vr["cameraRotation"]
        # world frame for CV: board plane z=0 -> subtract board_z from camera z
        C = [loc["x"], loc["y"], loc["z"] - board_z]
        R, t = rig.ue_pose_to_opencv(C, rot["pitch"], rot["yaw"], rot["roll"])
        if world_size is not None and aim is not None:
            x0, y0, side = tight_crop(vr["fov"], R, t,
                                      [aim[0], aim[1], aim[2] - board_z], world_size, w, h)
        else:
            x0, y0, side = crop_window(w, h)
        rgb = cv2.resize(img[y0:y0 + side, x0:x0 + side], (OUT, OUT),
                         interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(out_dir, "view_%02d.png" % i), rgb)

        mimg = decode(vm["png_b64"])
        mask = to_mask(mimg, x0, y0, side)
        cv2.imwrite(os.path.join(out_dir, "mask_%02d.png" % i), mask)

        K = adjust_K(vr["fov"], w, h, x0, y0, side)

        # sanity: project the aim point; it must fall inside the mask bbox (pad 15%)
        ok = True
        if aim:
            uv, depth = rig.project([aim[0], aim[1], aim[2] - board_z], R, t, K)
            ys, xs = np.where(mask > 0)
            if len(xs) == 0:
                ok = False
            else:
                pad = 0.15 * OUT
                ok = (xs.min() - pad <= uv[0, 0] <= xs.max() + pad and
                      ys.min() - pad <= uv[0, 1] <= ys.max() + pad and depth[0] > 0)
        if not ok:
            n_bad += 1
        entries.append({
            "image": "view_%02d.png" % i, "mask": "mask_%02d.png" % i,
            "el": vr.get("el"), "az": vr.get("az"), "fov": vr["fov"],
            "K": K.tolist(), "R": R.tolist(), "t": t.tolist(),
            "image_size": [OUT, OUT], "mask_px": int((mask > 0).sum()),
            "sanity_ok": bool(ok),
        })

    json.dump(entries, open(os.path.join(out_dir, "cameras.json"), "w"), indent=1)
    meta = {
        "asset": obj, "variant": var, "units": "cm",
        "world_frame": "board plane z=0, +z up (UE z minus %.1f)" % board_z,
        "convention": "world_to_camera, OpenCV (+z fwd, +y down)",
        "volume_cm3": vol["volume_cm3"] if vol else None,
        "bbox_cm": vol["bbox_cm"] if vol else None,
        "aim_ue": d.get("aim"), "radius_cm": d.get("radius"),
        "lighting": d.get("lighting"), "yaw_offset_deg": d.get("yaw_offset"),
    }
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    print("%s/var%d: %d views, %d sanity-fail, vol=%s cm3" %
          (obj, var, len(entries), n_bad, meta["volume_cm3"]))
    return n_bad


def process_masks_only(path):
    """Re-extract masks for existing render dirs (RGB + cameras.json untouched).

    The mask redo pass lifts object + cameras by job["lift"] cm so the emissive
    object hangs in empty air (no Lumen glow on nearby surfaces). Relative
    geometry equals the RGB pass, so existing cameras.json stays valid.
    """
    d0 = load_result(path)
    jobs = d0["jobs"] if "jobs" in d0 else [d0]
    for d in jobs:
        obj, var = d["obj"], d["var"]
        out_dir = os.path.join(OUT_ROOT, obj, "var%d" % var)
        cams = json.load(open(os.path.join(out_dir, "cameras.json")))
        n_bad = 0
        for i, vm in enumerate(d["mask"]):
            img = decode(vm["png_b64"])
            h, w = img.shape[:2]
            x0, y0, side = crop_window(w, h)
            e = cams[i]
            K, R, t = np.array(e["K"]), np.array(e["R"]), np.array(e["t"])
            aim = d.get("aim")
            aim_uv = None
            if aim:
                uv, _ = rig.project([aim[0], aim[1], aim[2] - float(d.get("board_z", 5.0))], R, t, K)
                aim_uv = (float(uv[0, 0]), float(uv[0, 1]))
            mask = to_mask(img, x0, y0, side, aim_uv=aim_uv)
            cv2.imwrite(os.path.join(out_dir, e["mask"]), mask)
            e["mask_px"] = int((mask > 0).sum())
            ok = True
            if aim_uv:
                ys, xs = np.where(mask > 0)
                if len(xs) == 0:
                    ok = False
                else:
                    pad = 0.15 * OUT
                    ok = (xs.min() - pad <= aim_uv[0] <= xs.max() + pad and
                          ys.min() - pad <= aim_uv[1] <= ys.max() + pad)
            e["sanity_ok"] = bool(ok)
            if not ok:
                n_bad += 1
        json.dump(cams, open(os.path.join(out_dir, "cameras.json"), "w"), indent=1)
        print("%s/var%d masks redone: %d views, %d sanity-fail" % (obj, var, len(cams), n_bad))


def process_split(paths):
    """v2 split-capture mode: merge part files (A=rgb 0-5 + setup meta,
    B=rgb 6-11, M=masks x12) into one job dict, then process normally.
    Parts are matched by their embedded obj/var; pass any number of files."""
    parts = {}
    for p in paths:
        d = load_result(p)
        key = (d["obj"], d["var"])
        parts.setdefault(key, {}).setdefault(d["part"], d)
    bad = 0
    for (obj, var), pp in sorted(parts.items()):
        missing = {"A", "B", "M"} - set(pp)
        if missing:
            print("SKIP %s/var%d: missing parts %s" % (obj, var, missing))
            continue
        job = dict(pp["A"])
        job.pop("part", None)
        job["rgb"] = pp["A"]["rgb"] + pp["B"]["rgb"]
        job["mask"] = pp["M"]["mask"]
        bad += process_job(job)
    if bad:
        print("WARNING: %d views failed the projection sanity check" % bad)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--split":
        process_split(args[1:])
    elif args and args[0] == "--masks-only":
        for p in args[1:]:
            process_masks_only(p)
    else:
        bad = 0
        for p in args:
            bad += process_file(p)
        if bad:
            print("WARNING: %d views failed the projection sanity check" % bad)
