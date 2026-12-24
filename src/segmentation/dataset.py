"""Dataset + augmentation for jewelry segmentation on the UE renders.

Layout: dataset/renders/<object>/var<k>/{view_XX.png, mask_XX.png}
Split is by OBJECT (sim2real proxy: unseen shapes at eval time).

Augmentation is deliberately heavy -- the UE set is small (~330 pairs), and
the sim->real story rests on the mask-based pipeline + domain randomization:
geometry (scale/crop/flip/rot90), photometry (brightness/contrast/hue/blur/
noise/jpeg), and background replacement behind the object mask.
"""
import glob
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.paths import ROOT

RENDERS = f"{ROOT}/dataset/renders"
VAL_OBJECTS = {"Upload_5996235"}          # held-out shapes


def list_pairs(split="train"):
    pairs = []
    for mask_path in sorted(glob.glob(os.path.join(RENDERS, "*", "var*", "mask_*.png"))):
        obj = os.path.normpath(mask_path).split(os.sep)[-3]
        img_path = mask_path.replace("mask_", "view_")
        if not os.path.exists(img_path):
            continue
        is_val = obj in VAL_OBJECTS
        if (split == "val") == is_val:
            pairs.append((img_path, mask_path))
    return pairs


def _rand_background(h, w, rng):
    kind = rng.randrange(4)
    if kind == 0:                                    # solid
        bg = np.full((h, w, 3), rng.randrange(256), np.uint8)
        bg[..., 0] = rng.randrange(256)
        bg[..., 1] = rng.randrange(256)
        bg[..., 2] = rng.randrange(256)
    elif kind == 1:                                  # noise
        bg = np.random.randint(0, 255, (h // 8, w // 8, 3), np.uint8)
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    elif kind == 2:                                  # gradient
        gx = np.linspace(rng.randrange(255), rng.randrange(255), w)
        gy = np.linspace(rng.randrange(255), rng.randrange(255), h)
        bg = np.clip(gx[None, :, None] * 0.5 + gy[:, None, None] * 0.5, 0, 255)
        bg = np.repeat(bg, 3, axis=2).astype(np.uint8)
    else:                                            # checker (board-like)
        sq = rng.randrange(16, 96)
        yy, xx = np.mgrid[0:h, 0:w]
        c = (((yy // sq) + (xx // sq)) % 2 * 255).astype(np.uint8)
        bg = np.stack([c, c, c], axis=2)
    return bg


class SegDataset(Dataset):
    def __init__(self, split="train", size=512):
        self.pairs = list_pairs(split)
        self.split = split
        self.size = size
        if not self.pairs:
            raise RuntimeError("no pairs for split=%s under %s" % (split, RENDERS))

    def __len__(self):
        return len(self.pairs)

    def _augment(self, img, mask, rng):
        h, w = img.shape[:2]
        # random scaled crop
        s = rng.uniform(0.6, 1.0)
        ch, cw = int(h * s), int(w * s)
        y0 = rng.randrange(0, h - ch + 1)
        x0 = rng.randrange(0, w - cw + 1)
        img = img[y0:y0 + ch, x0:x0 + cw]
        mask = mask[y0:y0 + ch, x0:x0 + cw]
        # flips / rot90
        if rng.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        k = rng.randrange(4)
        if k:
            img, mask = np.rot90(img, k), np.rot90(mask, k)
        img = np.ascontiguousarray(img)
        mask = np.ascontiguousarray(mask)
        # background replacement
        if rng.random() < 0.35 and mask.any():
            bg = _rand_background(*img.shape[:2], rng=rng)
            m3 = (mask > 0)[..., None]
            img = np.where(m3, img, bg)
        # photometry
        img = img.astype(np.float32)
        img = img * rng.uniform(0.6, 1.4) + rng.uniform(-25, 25)
        if rng.random() < 0.5:                       # channel/hue jitter
            img *= np.array([rng.uniform(0.85, 1.15) for _ in range(3)])
        img = np.clip(img, 0, 255).astype(np.uint8)
        if rng.random() < 0.3:
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 2.0))
        if rng.random() < 0.3:                       # sensor noise
            img = np.clip(img.astype(np.int16) +
                          np.random.normal(0, rng.uniform(2, 10), img.shape),
                          0, 255).astype(np.uint8)
        if rng.random() < 0.3:                       # jpeg artifacts
            q = rng.randrange(40, 95)
            _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return img, mask

    def __getitem__(self, i):
        img_path, mask_path = self.pairs[i]
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        mask = (cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        if self.split == "train":
            rng = random.Random()
            img, mask = self._augment(img, mask, rng)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        x = torch.from_numpy(img[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0
        x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / \
            torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        y = torch.from_numpy(mask.copy()).float()[None]
        return x, y
