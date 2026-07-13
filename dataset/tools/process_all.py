"""Process the model_main 9-camera capture set into the dataset schema.

Inputs:
  - 8 ring RGB tool-result .txt files and 8 ring mask .txt files (base64 JSON).
  - nadir RGB + nadir mask: extracted from the session transcript JSONL (inline).
Outputs (E:/Spurious-Gold/dataset/renders/model_main):
  - view_00..08.png (1024x1024 RGB), mask_00..08.png (1024 binary)
  - cameras.json, meta.json, README_UNITS.txt
Also runs a projection sanity check per camera.
"""
import sys, os, json, base64, re, struct
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import rig

OUT = "E:/Spurious-Gold/dataset/renders/model_main"
TR = "C:/Users/visha_bbk584b/.claude/projects/C--Users-visha-bbk584b-Documents-Unreal-Projects-suspeciousgold/54050c20-e9e0-4bd6-b401-424f5c08b974"
TRANSCRIPT = TR + ".jsonl"
TRES = TR + "/tool-results"

# tool-result files in capture order (view_01..08)
RGB_FILES = [TRES + "/mcp-unreal-mcp-call_tool-%s.txt" % s for s in
             ["1782661178441", "1782661180073", "1782661182462", "1782661184318",
              "1782661186876", "1782661188551", "1782661190447", "1782661191967"]]
MASK_FILES = [TRES + "/mcp-unreal-mcp-call_tool-%s.txt" % s for s in
              ["1782661359006", "1782661360354", "1782661362726", "1782661364726",
               "1782661366686", "1782661368955", "1782661370682", "1782661372376"]]

B64 = re.compile(r'"data":"([A-Za-z0-9+/=]+)"\},"cameraLocation":\{[^}]*\},'
                 r'"cameraRotation":\{"pitch":([-0-9.eE]+),"yaw":([-0-9.eE]+),"roll":([-0-9.eE]+)\}')

def decode_png(b64):
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)  # BGR

def read_toolresult_png(path):
    txt = open(path, "r", encoding="utf-8", errors="replace").read()
    m = re.search(r'"data":"([A-Za-z0-9+/=]+)"', txt)
    return decode_png(m.group(1))

def extract_nadir_from_transcript():
    """Return (rgb_img, mask_img) for the nadir (pitch=-90) inline captures."""
    txt = open(TRANSCRIPT, "r", encoding="utf-8", errors="replace").read()
    txt = txt.replace('\\"', '"')   # un-escape JSON-encoded tool-result strings
    nadir = []
    for m in B64.finditer(txt):
        pitch = float(m.group(2))
        if abs(pitch + 90) < 0.5:
            nadir.append(decode_png(m.group(1)))
    # distinguish by brightness: RGB nadir is bright (grid), mask nadir mostly black
    rgb = mask = None
    for img in nadir:
        if img is None:
            continue
        if img.mean() > 35:
            rgb = img
        else:
            mask = img
    return rgb, mask

def center_square(img):
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]

def make_rgb(img):
    return cv2.resize(center_square(img), (1024, 1024), interpolation=cv2.INTER_LINEAR)

def make_mask(img):
    crop = center_square(img)
    mn = crop.min(axis=2)                      # white-only test
    m = (mn >= 160).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == big).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    m1024 = cv2.resize(m * 255, (1024, 1024), interpolation=cv2.INTER_NEAREST)
    return m1024

def main():
    cams = rig.build_rig([0, 0, 2.037], 12.0, rig.RIG_LAYOUT)
    K = rig.K_centercrop_resize(rig.K_from_fov(90, 664, 856), 664, 856, 1024)
    nadir_rgb, nadir_mask = extract_nadir_from_transcript()
    print("nadir extracted: rgb=%s mask=%s" % (nadir_rgb is not None, nadir_mask is not None))

    entries = []
    print("\n%-8s %-22s %-22s %s" % ("view", "centroid_px(check)", "origin_px", "mask_px bbox"))
    for i, c in enumerate(cams):
        if i == 0:
            rgb_raw, mask_raw = nadir_rgb, nadir_mask
        else:
            rgb_raw = read_toolresult_png(RGB_FILES[i - 1])
            mask_raw = read_toolresult_png(MASK_FILES[i - 1])
        cv2.imwrite("%s/view_%02d.png" % (OUT, i), make_rgb(rgb_raw))
        mask = make_mask(mask_raw)
        cv2.imwrite("%s/mask_%02d.png" % (OUT, i), mask)

        R, t = rig.ue_pose_to_opencv(c["loc"], c["pitch"], c["yaw"], c["roll"])
        # sanity projection (1024 K)
        uvc, _ = rig.project([0, 0, 2.037], R, t, K)
        uvo, _ = rig.project([0, 0, 0], R, t, K)
        ys, xs = np.where(mask > 0)
        bbox = "x[%d,%d] y[%d,%d]" % (xs.min(), xs.max(), ys.min(), ys.max()) if len(xs) else "EMPTY"
        print("%-8s (%6.1f,%6.1f)        (%6.1f,%6.1f)        %6d  %s" %
              (c["name"], uvc[0, 0], uvc[0, 1], uvo[0, 0], uvo[0, 1], int((mask > 0).sum()), bbox))
        entries.append({
            "image": "view_%02d.png" % i, "mask": "mask_%02d.png" % i,
            "K": K.tolist(), "R": R.tolist(), "t": t.tolist(),
            "image_size": [1024, 1024],
        })

    json.dump(entries, open("%s/cameras.json" % OUT, "w"), indent=2)
    meta = {"asset": "model_main", "volume_cm3": 1.2636, "units": "cm",
            "world_frame": "board plane z=0, +z up",
            "convention": "world_to_camera, OpenCV (+z fwd, +y down)",
            "rig": "9-cam: 1 nadir + 4@45deg + 4@18deg, radius 12cm, aim (0,0,2.037)",
            "intrinsics_note": "native 664x856 FOV90 -> center-square crop -> 1024; fx=fy=cx=cy=512"}
    json.dump(meta, open("%s/meta.json" % OUT, "w"), indent=2)
    print("\nwrote cameras.json + meta.json")

if __name__ == "__main__":
    main()
