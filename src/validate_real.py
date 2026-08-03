"""End-to-end validation of the phone-capture pipeline on the 12 REAL gold objects.

Runs the FULL deploy path exactly as the app does -- run_images_charuco(): ChArUco detect ->
board-focal calibration -> pose -> REAL board-crop segmentation (the seg model, NOT the hand
masks) -> space carve -> correction regressor -> volume -> density verdict. Compares the
predicted volume to the physics truth (weight / nominal_density) and prints the density call.

This is the deployment number a user would actually get (seg-model masks, board scale from
meta.board_bar_mm). It differs from the regressor's leave-one-out CV in two ways: it uses the
seg model's masks (train/deploy mask gap) and the object was in the regressor's training set.

Run:  python -m src.validate_real
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from src.charuco import BoardSpec
from src.regressor.carve_real import NOMINAL_DENSITY
from web.pipeline import Pipeline, run_images_charuco

REAL = "E:/Spurious-Gold/dataset/real"


def main():
    pipe = Pipeline().load()
    # "re-scan / enrolled" accuracy is only meaningful on the objects the regressor was
    # actually trained on. Read that set from the regressor CSV so newly-collected but
    # un-enrolled objects don't pollute the number.
    import csv
    enrolled = set()
    csvp = "E:/Spurious-Gold/dataset/regressor/real_gold_hull_data.csv"
    if os.path.exists(csvp):
        for r in csv.DictReader(open(csvp)):
            enrolled.add(r["object"].replace("realgold_", ""))
    print(f"seg(real)={pipe.seg_real_source} iou={pipe.real_test_iou}  reg={pipe.reg_capture_source}")
    print(f"enrolled objects: {sorted(enrolled)}\n")
    print(f"{'obj':>4} {'kt':>4} {'n':>2} {'hfov':>5} {'focal':>15} "
          f"{'V_pred':>7} {'V_true':>7} {'err%':>6} {'rho':>6}  density")
    errs, rows = [], []
    for folder in sorted(glob.glob(os.path.join(REAL, "*"))):
        mp = os.path.join(folder, "meta.json")
        if not os.path.isdir(folder) or not os.path.exists(mp):
            continue
        meta = json.load(open(mp))
        if enrolled and meta.get("object") not in enrolled:
            continue
        bar = float(meta.get("board_bar_mm") or 100.0)
        spec = BoardSpec(square_length_mm=20.0 * bar / 100.0, marker_length_mm=15.0 * bar / 100.0)
        imgs = [p for p in sorted(glob.glob(os.path.join(folder, "*")))
                if not os.path.basename(p).startswith("mask_")
                and p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        karat = meta["declared_karat"]
        res = run_images_charuco(pipe, imgs, weight_g=float(meta["weight_g"]),
                                 declared_karat=karat, spec=spec)
        v_true = float(meta["weight_g"]) / NOMINAL_DENSITY[karat]
        v_pred = res.get("predicted_volume_cm3")
        dens = res.get("density", {})
        if v_pred is None:
            print(f"{meta['object']:>4} {karat:>4} {res.get('n_views_used',0):>2} "
                  f"{str(res.get('hfov_deg')):>5} {res.get('focal_source',''):>15}  "
                  f"LOW CONFIDENCE / error: {res.get('error','abstain')}")
            continue
        err = abs(v_pred - v_true) / v_true
        errs.append(err)
        rows.append({"obj": meta["object"], "v_pred": round(v_pred, 4), "v_true": round(v_true, 4),
                     "err_pct": round(100 * err, 1), "density_status": dens.get("status"),
                     "measured_density": dens.get("measured_density"),
                     "hfov": res.get("hfov_deg"), "focal_source": res.get("focal_source"),
                     "n_views": res.get("n_views_used")})
        print(f"{meta['object']:>4} {karat:>4} {res.get('n_views_used',0):>2} "
              f"{str(res.get('hfov_deg')):>5} {res.get('focal_source',''):>15} "
              f"{v_pred:7.3f} {v_true:7.3f} {100*err:6.1f} "
              f"{dens.get('measured_density',0):6.2f}  {dens.get('status','')}")

    if errs:
        e = np.array(errs)
        print(f"\nEND-TO-END (seg masks): n={len(e)}  median {100*np.median(e):.1f}%  "
              f"mean {100*np.mean(e):.1f}%  p90 {100*np.percentile(e,90):.1f}%  max {100*np.max(e):.1f}%")
    json.dump({"rows": rows,
               "median_pct": round(float(100 * np.median(errs)), 2) if errs else None,
               "mean_pct": round(float(100 * np.mean(errs)), 2) if errs else None},
              open("E:/Spurious-Gold/runs/regressor/validate_real.json", "w"), indent=2)


if __name__ == "__main__":
    main()
