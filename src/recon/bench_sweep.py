"""Plane-sweep top-surface height on the real captures, compared with the silhouette height cap.

For each object: fine strict hull (tol 1 px) -> silhouette cap h_cap (tau 0.98) -> photo-
consistency sweep over z in [0, hull top]. Reports the sweep's best height, how peaked the
score curve is (peak_contrast; ~0 means no usable texture signal), and the hull volume capped
at the sweep height, so it can be scored with the same LOO as bench_real.

Run:  python -m src.recon.bench_sweep [--masks hand|seg] [--objects 01,02]
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import time

import numpy as np

from src.recon import hull as H
from src.recon.bench_real import ROUNDED_WEIGHT, loo
from src.recon.data import REPO, load_capture, object_ids
from src.recon.plane_sweep import sweep


def run_object(obj, masks):
    cap = load_capture(obj, masks=masks)
    t0 = time.time()
    kept, dropped = H.reject_inconsistent_views(cap.views, cap.center_xy)
    keep = [i for i in range(len(cap.views)) if i not in dropped]
    cap = dataclasses.replace(cap, views=kept, names=[cap.names[i] for i in keep],
                              paths=[cap.paths[i] for i in keep])
    fh = H.fine_hull(cap.views, cap.center_xy, voxel=0.01, allow_miss=0, tol_px=1)
    c = H.height_cap(fh, cap.views, cap.center_xy, tau=0.98)
    r = {"object": obj, "v_true": cap.v_true, "hull_fine_t1": fh.volume,
         "cap98_t1": c["v_cap"], "h_cap": c["h_cap"], "h_top": c.get("h_top", 0.0)}
    ijk = np.argwhere(fh.occ)
    ext = (ijk.max(0) - ijk.min(0) + 1) * fh.voxel
    r["bbox_z"], r["bbox_long"] = float(ext[2]), float(max(ext[0], ext[1]))
    s = sweep(cap, h_max_cm=r["h_top"] + 0.05)
    if s is None:
        r.update(h_sweep=float("nan"), peak_contrast=0.0, peak_score=0.0, v_sweep=0.0)
    else:
        r.update(h_sweep=s["h_best"], peak_contrast=s["peak_contrast"],
                 peak_score=s["peak_score"], n_valid_px=s["n_valid_px"], ref_view=s["ref_view"],
                 v_sweep=H.capped(fh, s["h_best"]).volume,
                 curve=json.dumps({"hs": np.round(s["hs"], 4).tolist(),
                                   "score": np.round(s["score"], 4).tolist()}))
    r["secs"] = round(time.time() - t0, 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", default="hand", choices=["hand", "seg"])
    ap.add_argument("--objects", default="")
    args = ap.parse_args()
    objs = args.objects.split(",") if args.objects else object_ids()
    rows = []
    for o in objs:
        r = run_object(o, args.masks)
        rows.append(r)
        print(f"{o}: Vt={r['v_true']:.3f}  h_cap {10 * r['h_cap']:.2f} mm  h_sweep "
              f"{10 * r['h_sweep']:.2f} mm (contrast {r['peak_contrast']:.3f})  "
              f"cap98 {r['cap98_t1'] / r['v_true']:4.2f}x  sweep {r['v_sweep'] / r['v_true']:4.2f}x"
              f"  {r['secs']}s", flush=True)
    out = os.path.join(REPO, "runs", "recon", f"sweep_{args.masks}.csv")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k == "curve", k))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for label, sub in (("ALL", rows),
                       ("01-12", [r for r in rows if r["object"] not in ROUNDED_WEIGHT])):
        if len(sub) < 4:
            continue
        print(f"\n=== {label}: n={len(sub)} ===")
        for m in ("hull_fine_t1", "cap98_t1", "v_sweep"):
            e = np.array(list(loo(sub, m).values()))
            if e.size:
                print(f"  {m:14s} LOO-scale med {np.median(e):5.1f}  mean {np.mean(e):5.1f}  "
                      f"p90 {np.percentile(e, 90):5.1f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
