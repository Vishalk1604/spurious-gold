"""Photo-consistency PLANE SWEEP for the height of an item's top surface.

Silhouettes cannot see how thick a coin is from top + 45-deg views, but its embossed top
surface can: a point on the top face at height h projects into the side views at a position
that depends on h (~0.8 px per 0.1 mm at 45 deg on these 4K phone shots). We back-project the
top-down view's object pixels onto the plane z = h, re-project into every side view, and score
how well the side views agree with the top view (local NCC on high-pass-filtered grey, robust
to the gold's smooth specular shading). The best-scoring h is the top-surface height.

This is classical plane-sweep stereo (Collins 1996) restricted to one unknown -- the same
photo-consistency signal Gaussian splatting / NeuS / MVS would exploit, without their need
for dozens of views.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.recon.hull import DEV, view_elevations


def _gray_hp(bgr, sigma=2.0):
    import cv2
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 0.8)                       # denoise JPEG
    hp = g - cv2.GaussianBlur(g, (0, 0), 4.0 * sigma)            # remove smooth shading
    return hp


def _box(x, k):
    return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)


def _ncc_map(a, b, k):
    ma, mb = _box(a, k), _box(b, k)
    va = _box(a * a, k) - ma * ma
    vb = _box(b * b, k) - mb * mb
    cov = _box(a * b, k) - ma * mb
    return cov / torch.sqrt(va.clamp_min(1e-4) * vb.clamp_min(1e-4))


def sweep(cap, h_max_cm, step_cm=0.005, win=15, erode_px=6, min_texture=2.0):
    """Returns dict(hs, score (n_h,), h_best, peak_contrast, per_view_best)."""
    import cv2
    views = cap.views
    el = view_elevations(views, cap.center_xy)
    ref = int(np.argmax(el))
    side = [i for i in range(len(views)) if i != ref and el[i] < 70.0]
    if not side or el[ref] < 60.0:
        return None
    vr = views[ref]
    m = vr.mask.astype(np.uint8)
    ys, xs = np.nonzero(m)
    pad = win + 4
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, m.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, m.shape[1])
    inner = cv2.erode(m, np.ones((2 * erode_px + 1,) * 2, np.uint8))[y0:y1, x0:x1] > 0
    ref_img = _gray_hp(cap.image(ref))[y0:y1, x0:x1]
    # only score textured pixels (embossing / engraving edges); flat specular areas carry
    # no height information
    tex = cv2.GaussianBlur(np.abs(ref_img), (0, 0), 3.0)
    valid = inner & (tex > min_texture)
    if valid.sum() < 200:
        valid = inner
    a = torch.from_numpy(ref_img).to(DEV)[None, None]
    valid_t = torch.from_numpy(valid).to(DEV)

    # reference pixel rays in world coords
    uu, vv = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    pix = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], 0)
    d = (vr.R.T @ np.linalg.inv(vr.K) @ pix).T                    # ray dirs (world)
    C = -vr.R.T @ np.asarray(vr.t).reshape(3)
    d_t = torch.tensor(d, dtype=torch.float32, device=DEV)
    C_t = torch.tensor(C, dtype=torch.float32, device=DEV)

    side_imgs = []
    for i in side:
        img = torch.from_numpy(_gray_hp(cap.image(i))).to(DEV)[None, None]
        v = views[i]
        side_imgs.append((img, torch.tensor(v.K, dtype=torch.float32, device=DEV),
                          torch.tensor(v.R, dtype=torch.float32, device=DEV),
                          torch.tensor(np.asarray(v.t).reshape(3), dtype=torch.float32, device=DEV)))

    hs = np.arange(0.0, h_max_cm + 1e-9, step_cm)
    scores = np.zeros((len(hs), len(side)))
    Hc, Wc = y1 - y0, x1 - x0
    for hi, h in enumerate(hs):
        lam = (h - C_t[2]) / d_t[:, 2]
        X = C_t[None] + lam[:, None] * d_t                          # points on plane z=h
        for si, (img, K, R, t) in enumerate(side_imgs):
            Xc = X @ R.T + t
            uvw = Xc @ K.T
            u = uvw[:, 0] / uvw[:, 2]
            w = uvw[:, 1] / uvw[:, 2]
            H, W = img.shape[-2:]
            grid = torch.stack([2 * u / (W - 1) - 1, 2 * w / (H - 1) - 1], -1).view(1, Hc, Wc, 2)
            b = F.grid_sample(img, grid, mode="bilinear", align_corners=True)
            ncc = _ncc_map(a, b, win)[0, 0]
            scores[hi, si] = float(ncc[valid_t].mean())
    mean = scores.mean(1)
    best = int(np.argmax(mean))
    contrast = float(mean[best] - np.median(mean))
    return {"hs": hs, "score": mean, "per_view": scores, "h_best": float(hs[best]),
            "peak_contrast": contrast, "peak_score": float(mean[best]),
            "n_valid_px": int(valid.sum()), "ref_view": cap.names[ref]}
