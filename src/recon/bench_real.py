"""Benchmark reconstruction methods on the real gold captures (dataset/real/*).

For every object: load calibrated views (hand or seg masks), run each method, compare the
raw geometric volume with V_true = weight / nominal karat density, then score a
leave-one-object-out (LOO) calibration so methods are compared on NOVEL objects:

  ratio-LOO : V_pred = V_method * median(V_true/V_method over the other objects)
              (one global scale factor -- the least a method needs)
  loglin-LOO: log V_true = a + b log V_method + c log flatness  (3 params, ridge)

Objects 13-18 have integer-gram weights (2, 2, 5, 4, 9, 7 g), so their labels carry up to
+-0.5 g rounding (+-25% for the 2 g pieces); they are reported separately.

Run:  python -m src.recon.bench_real [--masks hand|seg] [--objects 01,02]
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np

from src.recon import hull as H
from src.recon.data import REPO, load_capture, object_ids

ROUNDED_WEIGHT = {"13", "14", "15", "16", "17", "18"}
CHAINS = {"17", "18"}                     # out of scope (plan: chains/filigree low-confidence)


def run_object(obj, masks):
    cap = load_capture(obj, masks=masks)
    views, cxy = cap.views, cap.center_xy
    t0 = time.time()
    r = {"object": obj, "n_views": len(views), "v_true": cap.v_true,
         "weight_g": cap.meta["weight_g"], "karat": cap.meta["declared_karat"],
         "hfov": round(cap.hfov, 1)}
    base = H.carve(views, [cxy[0] - 4, cxy[1] - 4, 0], [cxy[0] + 4, cxy[1] + 4, 5], 0.04,
                   allow_miss=1)
    r["hull_base"] = base.volume                                   # current deploy config
    strict = H.carve(views, [cxy[0] - 4, cxy[1] - 4, 0], [cxy[0] + 4, cxy[1] + 4, 5], 0.04,
                     allow_miss=0)
    r["hull_base_strict"] = strict.volume
    for tol in (1, 2):
        fh = H.fine_hull(views, cxy, voxel=0.01, allow_miss=0, tol_px=tol)
        r[f"hull_fine_t{tol}"] = fh.volume
        for tau in (0.95, 0.98, 0.99):
            c = H.height_cap(fh, views, cxy, tau=tau)
            r[f"cap{int(tau * 100)}_t{tol}"] = c["v_cap"]
            if tau == 0.98:
                r[f"h_cap_t{tol}"] = c["h_cap"]
                r[f"h_top_t{tol}"] = c.get("h_top", 0.0)
        if tol == 1:
            ijk = np.argwhere(fh.occ)
            ext = (ijk.max(0) - ijk.min(0) + 1) * fh.voxel if ijk.size else np.zeros(3)
            hs = np.sort(ext[:2])
            r["bbox_z"] = float(ext[2])
            r["bbox_long"] = float(hs[1])
            r["bbox_short"] = float(hs[0])
            r["voxel_fine"] = fh.voxel
    # robust variant: drop views whose silhouette contradicts the others, then strict fine hull
    kept, dropped = H.reject_inconsistent_views(views, cxy)
    r["dropped"] = ";".join(cap.names[i] for i in dropped)
    fr = H.fine_hull(kept, cxy, voxel=0.01, allow_miss=0, tol_px=1)
    r["hull_fine_r"] = fr.volume
    for tau in (0.98, 0.99):
        c = H.height_cap(fr, kept, cxy, tau=tau)
        r[f"cap{int(tau * 100)}_r"] = c["v_cap"]
        if tau == 0.98:
            r["h_cap_r"] = c["h_cap"]
    r["secs"] = round(time.time() - t0, 1)
    return r


def _bounds_feats(x, key):
    """log hull (upper bound) and log capped hull (lower-ish bound) for a 'hull|cap' key."""
    hk, ck = key.split("|")
    return [1.0, np.log(x[hk]), np.log(max(x[ck], 1e-4))]


def loo(rows, key, feats=False):
    """Leave-one-object-out % errors for a method column (or 'hull_col|cap_col' pair)."""
    errs = {}
    pair = "|" in key
    for i, r in enumerate(rows):
        ok = (lambda x: x[key.split("|")[0]] > 0) if pair else (lambda x: x[key] > 0)
        tr = [x for j, x in enumerate(rows) if j != i and ok(x)]
        if not ok(r) or len(tr) < 3:
            continue
        if pair:
            X = np.array([_bounds_feats(x, key) for x in tr])
            y = np.log([x["v_true"] for x in tr])
            lam = 0.1 * np.eye(3)
            lam[0, 0] = 0
            w = np.linalg.solve(X.T @ X + lam, X.T @ y)
            pred = float(np.exp(np.array(_bounds_feats(r, key)) @ w))
        elif not feats:
            k = np.median([x["v_true"] / x[key] for x in tr])
            pred = r[key] * k
        else:
            X = np.array([[1.0, np.log(x[key]), np.log(max(x["bbox_z"], 1e-3) /
                                                       max(x["bbox_long"], 1e-3))] for x in tr])
            y = np.log([x["v_true"] for x in tr])
            lam = 0.1 * np.eye(3)
            lam[0, 0] = 0
            w = np.linalg.solve(X.T @ X + lam, X.T @ y)
            xr = np.array([1.0, np.log(r[key]), np.log(max(r["bbox_z"], 1e-3) /
                                                       max(r["bbox_long"], 1e-3))])
            pred = float(np.exp(xr @ w))
        errs[r["object"]] = 100.0 * abs(pred - r["v_true"]) / r["v_true"]
    return errs


def summarize(rows, methods):
    print(f"\n{'method':18s} {'raw ratio med':>13s} {'ratio spread':>12s} "
          f"{'LOO-scale med/mean/p90':>24s} {'LOO-loglin med/mean/p90':>24s}")
    out = {}
    for m in methods:
        if "|" in m:
            e = np.array(list(loo(rows, m).values()))
            print(f"{m:18s} {'':13s} {'':12s} {'(2-feature log fit)':>24s} "
                  f"{np.median(e):5.1f}/{np.mean(e):5.1f}/{np.percentile(e, 90):5.1f}")
            out[m] = {"loo_bounds": loo(rows, m)}
            continue
        rr = np.array([r[m] / r["v_true"] for r in rows if r[m] > 0])
        spread = float(np.std(np.log(rr))) if rr.size else float("nan")
        e1 = np.array(list(loo(rows, m).values()))
        e2 = np.array(list(loo(rows, m, feats=True).values()))
        s = lambda e: f"{np.median(e):5.1f}/{np.mean(e):5.1f}/{np.percentile(e, 90):5.1f}"
        print(f"{m:18s} {np.median(rr):13.2f} {spread:12.3f} {s(e1):>24s} {s(e2):>24s}")
        out[m] = {"ratio_median": float(np.median(rr)), "log_ratio_std": spread,
                  "loo_scale": loo(rows, m), "loo_loglin": loo(rows, m, feats=True)}
    return out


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
        print(f"{o}: Vt={r['v_true']:.3f}  base {r['hull_base'] / r['v_true']:4.2f}x  "
              f"strict {r['hull_base_strict'] / r['v_true']:4.2f}x  "
              f"fine {r['hull_fine_t1'] / r['v_true']:4.2f}x  "
              f"cap98 {r['cap98_t1'] / r['v_true']:4.2f}x  (h_cap {10 * r['h_cap_t1']:.2f} mm "
              f"of hull top {10 * r['h_top_t1']:.2f} mm)  | robust: fine "
              f"{r['hull_fine_r'] / r['v_true']:4.2f}x cap98 {r['cap98_r'] / r['v_true']:4.2f}x"
              f"{'  dropped ' + r['dropped'] if r['dropped'] else ''}  {r['secs']}s", flush=True)
    out = os.path.join(REPO, "runs", "recon", f"real_{args.masks}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    keys = list(rows[0].keys())
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    methods = ["hull_base", "hull_base_strict", "hull_fine_t1", "cap98_t1",
               "hull_fine_r", "cap98_r", "cap99_r",
               "hull_base|cap98_r", "hull_fine_r|cap98_r", "hull_fine_r|cap99_r"]
    for label, sub in (("ALL", rows),
                       ("no chains", [r for r in rows if r["object"] not in CHAINS]),
                       ("01-12 (exact weights)", [r for r in rows if r["object"] not in ROUNDED_WEIGHT])):
        if len(sub) >= 4:
            print(f"\n=== {label}: n={len(sub)} ({args.masks} masks) ===")
            summarize(sub, methods)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
