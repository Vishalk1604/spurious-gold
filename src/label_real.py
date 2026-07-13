"""Auto-label real jig captures with SAM -> binary object masks for training/validation.

Our captures always have the item at the CENTRE of the ChArUco board, so we can prompt
SAM automatically with ZERO clicks: a positive point at the board centre (where the object
sits) + negative points on the board's outer corners (which are NOT the object). Detected
ChArUco corners give us those pixel locations directly -- no camera pose or K needed.

Modes:
  --check         no SAM; just detect the board and save prompt-overlay previews (verify
                  the auto-prompt lands on your object BEFORE installing SAM).
  (default)       run SAM with the board-centre auto-prompt -> mask_XX.png + overlay.
  --interactive   click positives (left) / negatives (right) yourself; Enter to accept.

Backends (auto-detected): sam2  >  segment_anything  >  mobile_sam.
Install ONE of:
  pip install "git+https://github.com/facebookresearch/segment-anything.git"   # SAM
      ckpt: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
  pip install "git+https://github.com/ChaoningZhang/MobileSAM.git"              # tiny/fast
      ckpt: mobile_sam.pt from that repo (weights/)
  pip install "git+https://github.com/facebookresearch/segment-anything-2.git" # SAM2 (best)

Usage:
  python -m src.label_real --in dataset/real/GoldItem/sess1 --check
  python -m src.label_real --in dataset/real/GoldItem/sess1 --ckpt models/sam_vit_b_01ec64.pth
  python -m src.label_real --in ring.jpg --interactive
"""
import argparse
import glob
import os

import cv2
import numpy as np

from src.charuco import BoardSpec, get_detector, detect_board

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


# --------------------------------------------------------------------------- prompts
def board_prompts(detector, bgr, n_neg=8):
    """Positive point at the board centre (object sits there) + negatives on the outer
    board corners. Returns (points Nx2, labels N) or None if the board isn't found."""
    cc, ci = detect_board(detector, bgr)
    if cc is None or len(cc) < 4:
        return None
    pts = np.asarray(cc, np.float32).reshape(-1, 2)
    center = pts.mean(axis=0)
    d = np.linalg.norm(pts - center, axis=1)
    outer = pts[np.argsort(d)[::-1][:n_neg]]                 # farthest corners = board edges
    coords = np.vstack([center[None], outer]).astype(np.float32)
    labels = np.array([1] + [0] * len(outer), np.int32)
    return coords, labels


def click_prompts(bgr):
    """Interactive: left-click = object (positive), right-click = background (negative),
    Enter/close = done. Needs matplotlib."""
    import matplotlib.pyplot as plt
    pos, neg = [], []
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    ax.set_title("LEFT = object   RIGHT = background   then close the window")

    def on_click(e):
        if e.xdata is None:
            return
        (pos if e.button == 1 else neg).append((e.xdata, e.ydata))
        ax.plot(e.xdata, e.ydata, "go" if e.button == 1 else "rx", ms=9)
        fig.canvas.draw()
    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()
    if not pos:
        return None
    coords = np.array(pos + neg, np.float32)
    labels = np.array([1] * len(pos) + [0] * len(neg), np.int32)
    return coords, labels


# --------------------------------------------------------------------------- SAM backends
class SAM:
    """Thin wrapper over sam2 / segment_anything / mobile_sam with one predict() API."""

    def __init__(self, ckpt=None, model="auto", sam2_config="sam2_hiera_l.yaml"):
        import torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.kind, self.predictor = self._load(model, ckpt, sam2_config)

    def _arch_from_ckpt(self, ckpt):
        n = os.path.basename(ckpt or "").lower()
        for a in ("vit_h", "vit_l", "vit_b", "vit_t"):
            if a in n:
                return a
        return "vit_t" if "mobile" in n else "vit_b"

    def _load(self, model, ckpt, sam2_config):
        order = [model] if model != "auto" else ["sam2", "segment_anything", "mobile_sam"]
        errs = []
        for m in order:
            try:
                if m == "sam2":
                    from sam2.build_sam import build_sam2
                    from sam2.sam2_image_predictor import SAM2ImagePredictor
                    net = build_sam2(sam2_config, ckpt, device=self.device)
                    return "sam2", SAM2ImagePredictor(net)
                if m == "segment_anything":
                    from segment_anything import sam_model_registry, SamPredictor
                    net = sam_model_registry[self._arch_from_ckpt(ckpt)](checkpoint=ckpt)
                    return "sam", SamPredictor(net.to(self.device))
                if m == "mobile_sam":
                    from mobile_sam import sam_model_registry, SamPredictor
                    net = sam_model_registry["vit_t"](checkpoint=ckpt)
                    net.eval()
                    return "mobile_sam", SamPredictor(net.to(self.device))
            except Exception as e:  # noqa: BLE001
                errs.append(f"{m}: {e}")
        raise RuntimeError("No SAM backend available. Install one (see module docstring).\n"
                           + "\n".join(errs))

    def predict(self, bgr, coords, labels):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(rgb)
        masks, scores, _ = self.predictor.predict(point_coords=coords, point_labels=labels,
                                                  multimask_output=True)
        return masks[int(np.argmax(scores))].astype(bool)


# --------------------------------------------------------------------------- mask cleanup
def clean_mask(m):
    """Keep the largest connected component and fill interior holes."""
    m = m.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == big).astype(np.uint8)
    ff = m.copy()
    h, w = m.shape
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    m[ff == 0] = 1                                            # enclosed holes -> object
    return m.astype(bool)


def overlay(bgr, mask=None, coords=None, labels=None):
    out = bgr.copy()
    if mask is not None:
        edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        out[edge > 0] = (0, 215, 232)                        # gold outline
        tint = out.copy(); tint[mask] = (0, 215, 232)
        out = cv2.addWeighted(out, 0.82, tint, 0.18, 0)
    if coords is not None:
        for (x, y), lb in zip(coords, labels):
            cv2.circle(out, (int(x), int(y)), 7, (60, 220, 60) if lb else (60, 60, 235), -1)
    return out


# --------------------------------------------------------------------------- driver
def mask_name(stem):
    return stem.replace("view_", "mask_") if stem.startswith("view_") else stem + "_mask"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="image file or capture folder")
    ap.add_argument("--out", default=None, help="output dir (default: alongside inputs)")
    ap.add_argument("--check", action="store_true", help="no SAM; save prompt-overlay previews only")
    ap.add_argument("--interactive", action="store_true", help="click prompts yourself")
    ap.add_argument("--model", default="auto", choices=["auto", "sam2", "segment_anything", "mobile_sam"])
    ap.add_argument("--ckpt", default=None, help="SAM checkpoint path")
    ap.add_argument("--sam2-config", default="sam2_hiera_l.yaml")
    ap.add_argument("--square-mm", type=float, default=None, help="override BoardSpec square size")
    args = ap.parse_args()

    spec = BoardSpec()
    if args.square_mm:
        spec.square_length_mm = args.square_mm
    detector = get_detector(spec)

    inp = args.inp
    files = ([inp] if os.path.isfile(inp)
             else [p for p in sorted(glob.glob(os.path.join(inp, "*")))
                   if p.lower().endswith(IMG_EXTS) and "mask" not in os.path.basename(p).lower()])
    if not files:
        print("No images found in", inp); return
    out_dir = args.out or (inp if os.path.isdir(inp) else os.path.dirname(inp) or ".")
    ov_dir = os.path.join(out_dir, "overlays")
    os.makedirs(out_dir, exist_ok=True); os.makedirs(ov_dir, exist_ok=True)

    sam = None
    if not args.check:
        sam = SAM(ckpt=args.ckpt, model=args.model, sam2_config=args.sam2_config)
        print(f"SAM backend: {sam.kind} on {sam.device}")

    ok = 0
    for p in files:
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            print("  skip (unreadable):", os.path.basename(p)); continue
        if args.interactive:
            prompt = click_prompts(bgr)
        else:
            prompt = board_prompts(detector, bgr)
        stem = os.path.splitext(os.path.basename(p))[0]

        if prompt is None:
            print(f"  {os.path.basename(p):20s} board not found -> use --interactive")
            continue
        coords, labels = prompt

        if args.check:
            cv2.imwrite(os.path.join(ov_dir, stem + "_prompt.png"),
                        overlay(bgr, coords=coords, labels=labels))
            print(f"  {os.path.basename(p):20s} prompt OK ({int(labels.sum())}+/{int((labels==0).sum())}-)")
            ok += 1
            continue

        mask = clean_mask(sam.predict(bgr, coords, labels))
        cv2.imwrite(os.path.join(out_dir, mask_name(stem) + ".png"), mask.astype(np.uint8) * 255)
        cv2.imwrite(os.path.join(ov_dir, stem + "_overlay.png"), overlay(bgr, mask, coords, labels))
        print(f"  {os.path.basename(p):20s} mask {int(mask.sum()):>8d}px -> {mask_name(stem)}.png")
        ok += 1

    what = "prompt previews" if args.check else "masks"
    print(f"\n{ok}/{len(files)} {what} written to {out_dir} (overlays in {ov_dir})")
    if args.check:
        print("Review overlays: green dot should sit on the object, red dots on the board. "
              "Then install SAM and rerun without --check.")


if __name__ == "__main__":
    main()
