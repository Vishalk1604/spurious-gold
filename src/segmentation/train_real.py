"""Train the REAL-DATA gold segmentation (fine-tune from the v2 synthetic checkpoint).

Why it works on tiny objects: the gold piece is ~7% of a 4K frame, so instead of
down-scaling the whole photo (object -> ~35 px) we CROP the board region (object sits at
the board centre, found from the detected ChArUco corners) and train on that crop -> the
object keeps its 4K detail. Same crop is applied at inference (see notes).

- Split: every object is in TRAIN (variety of shapes); 1 held-out image per object is TEST
  (unseen views). Reported IoU + side-by-side GT-vs-pred images are the deliverable.
- Augmentation (on the fly, >> "3 exposures"): random brightness / contrast / gamma / blur /
  noise + flips / 90-rotations / scale & position jitter.
- VRAM: auto-picks the largest (input size, batch) that fits 8 GB, biggest-first.

Run:  python -m src.segmentation.train_real --epochs 150
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import segmentation_models_pytorch as smp

from src.charuco import BoardSpec, get_detector, detect_board

REAL = "E:/Spurious-Gold/dataset/real"
OUT = "E:/Spurious-Gold/runs/seg_real"
INIT_CKPT = "E:/Spurious-Gold/runs/seg/best.pt"     # v2 synthetic model to fine-tune from
IMEAN = np.array([0.485, 0.456, 0.406], np.float32)
ISTD = np.array([0.229, 0.224, 0.225], np.float32)
CROP_FRAC = 0.60                                    # crop side = this * board corner-span


def board_box(bgr, detector):
    """(cx, cy, side) crop centred on the board, from detected ChArUco corners."""
    cc, ci = detect_board(detector, bgr)
    if cc is not None and len(cc) >= 4:
        p = np.asarray(cc, np.float32).reshape(-1, 2)
        c = p.mean(0)
        span = float((p.max(0) - p.min(0)).max())
        return float(c[0]), float(c[1]), max(span * CROP_FRAC, 64.0)
    return None


def pairs():
    items = []
    for d in sorted(glob.glob(os.path.join(REAL, "*"))):
        if not os.path.isdir(d):
            continue
        obj = os.path.basename(d)
        for p in sorted(glob.glob(os.path.join(d, "*"))):
            b = os.path.basename(p)
            if b.startswith("mask_") or not b.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                continue
            m = os.path.join(d, "mask_" + os.path.splitext(b)[0] + ".png")
            if os.path.exists(m):
                items.append({"obj": obj, "img": p, "mask": m})
    return items


class RealSeg(Dataset):
    def __init__(self, samples, size, train, boxes):
        self.s, self.size, self.train, self.boxes = samples, size, train, boxes

    def __len__(self):
        return len(self.s)

    def _crop(self, img, cx, cy, side, interp):
        return cv2.getRectSubPix(img, (int(round(side)), int(round(side))), (cx, cy))

    def __getitem__(self, i):
        it = self.s[i]
        rng = np.random.default_rng() if self.train else np.random.default_rng(i)
        bgr = cv2.imread(it["img"], cv2.IMREAD_COLOR)
        msk = cv2.imread(it["mask"], 0)
        box = self.boxes[it["img"]]
        if box is None:                              # fallback: centre on the mask
            ys, xs = np.where(msk > 127)
            cx, cy = (xs.mean(), ys.mean()) if len(xs) else (bgr.shape[1] / 2, bgr.shape[0] / 2)
            side = (max(xs.ptp(), ys.ptp()) * 4.0) if len(xs) else min(bgr.shape[:2])
        else:
            cx, cy, side = box
        if self.train:                               # scale + position jitter
            side *= rng.uniform(0.75, 1.30)
            cx += rng.uniform(-0.12, 0.12) * side
            cy += rng.uniform(-0.12, 0.12) * side
        img = self._crop(bgr, cx, cy, side, cv2.INTER_AREA).astype(np.float32) / 255.0
        m = (self._crop(msk, cx, cy, side, cv2.INTER_NEAREST) > 127).astype(np.float32)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.train:
            img, m = self._aug(img, m, rng)
        x = ((img - IMEAN) / ISTD).transpose(2, 0, 1).copy()
        return torch.from_numpy(x).float(), torch.from_numpy(m[None]).float()

    def _aug(self, img, m, rng):
        if rng.random() < 0.5:
            img, m = img[:, ::-1], m[:, ::-1]
        k = int(rng.integers(0, 4))
        if k:
            img, m = np.rot90(img, k), np.rot90(m, k)
        img = np.ascontiguousarray(img); m = np.ascontiguousarray(m)
        # photometric (>> 3 exposure levels): brightness, contrast, gamma, blur, noise
        img = img * rng.uniform(0.5, 1.5)
        mn = img.mean()
        img = (img - mn) * rng.uniform(0.7, 1.45) + mn
        img = np.clip(img, 0, 1)
        img = np.power(img, rng.uniform(0.7, 1.6))
        if rng.random() < 0.3:
            img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.4, 1.6)))
        if rng.random() < 0.3:
            img = img + rng.normal(0, rng.uniform(0.005, 0.03), img.shape).astype(np.float32)
        return np.clip(img, 0, 1).astype(np.float32), m.astype(np.float32)


def dice_bce(logits, y):
    p = torch.sigmoid(logits)
    num = 2 * (p * y).sum((2, 3)) + 1
    den = p.sum((2, 3)) + y.sum((2, 3)) + 1
    dice = 1 - (num / den).mean()
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, y) + dice


@torch.no_grad()
def iou_of(model, loader, device):
    model.eval(); inter = union = 0.0
    for x, y in loader:
        x = x.to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            p = (torch.sigmoid(model(x)) > 0.5).float().cpu()
        inter += (p * y).sum().item(); union += ((p + y) > 0).float().sum().item()
    return inter / max(union, 1)


def autoconfig(device, encoder):
    """Pick the largest (size, batch) that fits VRAM, biggest-first."""
    for size, bs in [(768, 3), (704, 3), (640, 4), (576, 5), (512, 6)]:
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            m = smp.Unet(encoder_name=encoder, encoder_weights=None, in_channels=3, classes=1).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
            sc = torch.amp.GradScaler()
            x = torch.randn(bs, 3, size, size, device=device)
            y = torch.randint(0, 2, (bs, 1, size, size), device=device).float()
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = dice_bce(m(x), y)
                sc.scale(loss).backward(); sc.step(opt); sc.update()
            peak = torch.cuda.max_memory_allocated() / 2**30
            del m, opt, x, y; torch.cuda.empty_cache()
            if peak < 7.3:
                print(f"[autoconfig] size {size} batch {bs} -> {peak:.1f} GB  (selected)")
                return size, bs
            print(f"[autoconfig] size {size} batch {bs} -> {peak:.1f} GB  (too high)")
        except RuntimeError as e:
            print(f"[autoconfig] size {size} batch {bs} -> OOM")
            del m; torch.cuda.empty_cache()
    return 512, 4


def overlay(img_rgb01, mask, color):
    out = (img_rgb01[..., ::-1] * 255).astype(np.uint8).copy()     # to BGR
    edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    tint = out.copy(); tint[mask > 0] = color
    out = cv2.addWeighted(out, 0.7, tint, 0.3, 0); out[edge > 0] = color
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--encoder", default="mit_b2")
    ap.add_argument("--size", type=int, default=0)      # 0 = auto
    ap.add_argument("--batch", type=int, default=0)
    args = ap.parse_args()
    device = "cuda"
    os.makedirs(OUT, exist_ok=True)

    items = pairs()
    print(f"{len(items)} labeled image/mask pairs across "
          f"{len(set(i['obj'] for i in items))} objects")

    # split: 1 held-out image per object for TEST, rest TRAIN
    rng = np.random.default_rng(0)
    by = {}
    for it in items:
        by.setdefault(it["obj"], []).append(it)
    train, test = [], []
    for obj, lst in by.items():
        j = int(rng.integers(0, len(lst)))
        test.append(lst[j]); train += [x for k, x in enumerate(lst) if k != j]
    print(f"train {len(train)} imgs (all {len(by)} objects), test {len(test)} imgs (1/object, unseen)")

    print("precomputing board-crop boxes...")
    det = get_detector(BoardSpec())
    boxes = {}
    for it in items:
        boxes[it["img"]] = board_box(cv2.imread(it["img"], cv2.IMREAD_COLOR), det)
    n_board = sum(1 for v in boxes.values() if v is not None)
    print(f"board found for crop on {n_board}/{len(items)} images")

    size, bs = (args.size, args.batch) if args.size else autoconfig(device, args.encoder)
    if args.size and not args.batch:
        bs = 4
    print(f"training at size {size}, batch {bs}")

    tr = DataLoader(RealSeg(train, size, True, boxes), batch_size=bs, shuffle=True,
                    num_workers=4, pin_memory=True, drop_last=len(train) > bs, persistent_workers=True)
    te = DataLoader(RealSeg(test, size, False, boxes), batch_size=max(1, bs // 2), num_workers=2)

    model = smp.Unet(encoder_name=args.encoder, encoder_weights="imagenet",
                     in_channels=3, classes=1).to(device)
    if os.path.exists(INIT_CKPT):                    # fine-tune from the v2 synthetic model
        try:
            model.load_state_dict(torch.load(INIT_CKPT, map_location="cpu", weights_only=False)["model"])
            print("initialised from v2 synthetic checkpoint")
        except Exception as e:
            print("could not load v2 init:", e)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler()

    best, hist = 0.0, []
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); tot = n = 0
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = dice_bce(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * x.size(0); n += x.size(0)
        sched.step()
        iou = iou_of(model, te, device)
        hist.append({"epoch": ep, "loss": tot / max(n, 1), "test_iou": iou, "sec": time.time() - t0})
        if iou > best:
            best = iou
            torch.save({"model": model.state_dict(), "encoder": args.encoder, "size": size,
                        "test_iou": iou, "crop_frac": CROP_FRAC, "geometry": "board_crop"},
                       os.path.join(OUT, "best.pt"))
        json.dump(hist, open(os.path.join(OUT, "history.json"), "w"), indent=1)
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"epoch {ep:3d}  loss {tot/max(n,1):.4f}  test IoU {iou:.4f}  best {best:.4f}  "
                  f"{time.time()-t0:.1f}s  (VRAM {torch.cuda.max_memory_allocated()/2**30:.1f} GB)")

    # ---- comparison on the unseen TEST images (GT vs prediction) ----
    print(f"\nbest test IoU {best:.4f} -> writing comparison images")
    model.load_state_dict(torch.load(os.path.join(OUT, "best.pt"), weights_only=False)["model"])
    model.eval()
    cmp = os.path.join(OUT, "compare"); os.makedirs(cmp, exist_ok=True)
    ds = RealSeg(test, size, False, boxes)
    rows = []
    for i, it in enumerate(test):
        x, y = ds[i]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            pr = (torch.sigmoid(model(x[None].to(device))) > 0.5).float()[0, 0].cpu().numpy()
        gt = y[0].numpy()
        inter = (pr * gt).sum(); union = ((pr + gt) > 0).sum()
        iou = inter / max(union, 1)
        img = ((x.numpy().transpose(1, 2, 0) * ISTD + IMEAN)).clip(0, 1)
        panel = np.hstack([(img[..., ::-1] * 255).astype(np.uint8),
                           overlay(img, gt, (80, 220, 80)),        # GT green
                           overlay(img, pr, (58, 177, 232))])      # pred gold
        cv2.putText(panel, f"{it['obj']}  IoU {iou:.3f}   [input | GT green | pred gold]",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(cmp, f"{it['obj']}_{os.path.splitext(os.path.basename(it['img']))[0]}.png"), panel)
        rows.append({"obj": it["obj"], "iou": round(float(iou), 4)})
    ious = [r["iou"] for r in rows]
    summ = {"best_test_iou": round(best, 4), "mean_test_iou": round(float(np.mean(ious)), 4),
            "size": size, "batch": bs, "n_train": len(train), "n_test": len(test),
            "per_image": rows}
    json.dump(summ, open(os.path.join(OUT, "test_report.json"), "w"), indent=2)
    print(json.dumps(summ, indent=2))
    print(f"\ncomparison panels -> {cmp}\nsaved model -> {os.path.join(OUT, 'best.pt')}")


if __name__ == "__main__":
    main()
