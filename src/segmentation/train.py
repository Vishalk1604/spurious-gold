"""Train the jewelry segmentation network (binary: object vs everything).

Model: SMP U-Net with a SegFormer (MiT-B2) encoder -- strong sim2real encoder,
fits an RTX 5060 8GB at 512px with batch 6 + AMP. Full run (~200 epochs over
the ~300-image UE set with heavy augmentation) takes well under the 24h budget;
most of the budget stays available for ablations.

Usage:
  python -m src.segmentation.train --smoke          # 1 epoch, quick check
  python -m src.segmentation.train --epochs 200     # real run
"""
import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader

import segmentation_models_pytorch as smp

from src.segmentation.dataset import SegDataset
from src.paths import ROOT

RUNS = f"{ROOT}/runs/seg"


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(2, 3)) + eps
    den = p.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + eps
    return 1 - (num / den).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    inter = union = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            p = (torch.sigmoid(model(x)) > 0.5).float()
        inter += (p * y).sum().item()
        union += ((p + y) > 0).float().sum().item()
    return inter / max(union, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--encoder", default="mit_b2")
    ap.add_argument("--smoke", action="store_true",
                    help="1 epoch, no checkpoint history")
    args = ap.parse_args()
    if args.smoke:
        args.epochs = 1

    device = "cuda"
    os.makedirs(RUNS, exist_ok=True)

    train_ds = SegDataset("train", args.size)
    val_ds = SegDataset("val", args.size)
    print("train %d  val %d" % (len(train_ds), len(val_ds)))
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=4, pin_memory=True, persistent_workers=True,
                          drop_last=True)
    val_ld = DataLoader(val_ds, batch_size=args.batch, num_workers=2,
                        pin_memory=True)

    model = smp.Unet(encoder_name=args.encoder, encoder_weights="imagenet",
                     in_channels=3, classes=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler()
    bce = torch.nn.BCEWithLogitsLoss()

    best = 0.0
    hist = []
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        tot = n = 0
        for x, y in train_ld:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(x)
                loss = bce(logits, y) + dice_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        sched.step()
        iou = evaluate(model, val_ld, device)
        dt = time.time() - t0
        print("epoch %3d  loss %.4f  val IoU %.4f  %.1fs  (VRAM %.1f GB)" %
              (ep, tot / max(n, 1), iou, dt,
               torch.cuda.max_memory_allocated() / 2**30))
        hist.append({"epoch": ep, "loss": tot / max(n, 1), "val_iou": iou,
                     "sec": dt})
        if iou > best:
            best = iou
            torch.save({"model": model.state_dict(), "encoder": args.encoder,
                        "size": args.size, "val_iou": iou},
                       os.path.join(RUNS, "best.pt"))
        json.dump(hist, open(os.path.join(RUNS, "history.json"), "w"), indent=1)
    print("best val IoU %.4f -> %s" % (best, os.path.join(RUNS, "best.pt")))


if __name__ == "__main__":
    main()
