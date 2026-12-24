"""Phase 5 full-pipeline evaluation on the held-out object.

Runs the REAL deployment pipeline end-to-end on the segmentation val object
(default Upload_5996235, which the seg net never trained on):

    RGB views --seg--> predicted masks --space carve--> V_hull + descriptors
              --correction regressor--> V_true --density--> verdict

and reports, per (object, variant):
  - mask IoU of predicted vs the ground-truth green-key masks (segmentation quality),
  - volume % error of the corrected prediction vs the true mesh volume,
  - that density cleanly separates genuine gold from plated brass at the same weight.

Writes runs/eval_pipeline_v2.json. Usage: python -m src.eval_pipeline [object]
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

from web.pipeline import (BOUNDS_MAX, BOUNDS_MIN, VOXEL, ALLOW_MISS,
                          Pipeline, run_folder)
from src.carving.space_carving import View, estimate_volume
from src.density import assess
from src.paths import ROOT

RENDERS = f"{ROOT}/dataset/renders"
OUT = f"{ROOT}/runs/eval_pipeline_v2.json"
GOLD_DENSITY_22K = 17.65      # g/cm^3 (mid 22K band) -> genuine weight for the object
BRASS_DENSITY = 8.5           # g/cm^3 plated-brass fake at the SAME declared karat


def mask_iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter) / float(union) if union else 1.0


def eval_object(pipe, obj):
    out = []
    for d in sorted(glob.glob(os.path.join(RENDERS, obj, "var*"))):
        cams = json.load(open(os.path.join(d, "cameras.json")))
        meta = json.load(open(os.path.join(d, "meta.json")))
        vtrue = float(meta["volume_cm3"])
        views, ious = [], []
        for e in cams:
            bgr = cv2.imread(os.path.join(d, os.path.basename(e["image"])), cv2.IMREAD_COLOR)
            gt = cv2.imread(os.path.join(d, os.path.basename(e["mask"])), 0) > 127
            pred = pipe.segment(bgr)
            if gt.any():                       # only score views the object is visible in
                ious.append(mask_iou(pred, gt))
            if pred.any():
                views.append(View(K=np.array(e["K"]), R=np.array(e["R"]),
                                  t=np.array(e["t"]), mask=pred))
        v_hull, desc, _ = estimate_volume(views, BOUNDS_MIN, BOUNDS_MAX, VOXEL,
                                          allow_miss=ALLOW_MISS)
        v_pred, abstain = pipe.correct(desc)
        rec = {"variant": meta["variant"], "n_views_used": len(views),
               "mask_iou_mean": round(float(np.mean(ious)), 4) if ious else None,
               "v_hull_cm3": round(float(v_hull), 4),
               "v_true_cm3": round(vtrue, 4),
               "low_confidence": bool(abstain),
               "v_pred_cm3": None if abstain else round(float(v_pred), 4),
               "vol_pct_error": None if abstain else round(100 * abs(v_pred - vtrue) / vtrue, 2)}
        out.append(rec)
    return out


def density_separation(v_pred):
    """At the genuine 22K weight, does density flag a same-weight brass fake?"""
    weight_genuine = v_pred * GOLD_DENSITY_22K
    genuine = assess(weight_genuine, v_pred, "22K")
    # a brass fake of the same declared karat weighs far less for this volume
    weight_brass = v_pred * BRASS_DENSITY
    fake = assess(weight_brass, v_pred, "22K")
    return {
        "declared_karat": "22K",
        "genuine": {"weight_g": round(weight_genuine, 2),
                    "measured_density": round(genuine.measured_density, 2),
                    "status": genuine.status},
        "plated_brass_same_karat": {"weight_g": round(weight_brass, 2),
                                    "measured_density": round(fake.measured_density, 2),
                                    "status": fake.status},
    }


def _honest_holdout_regressor(obj):
    """Train a correction regressor that EXCLUDES `obj` (procedural + the other real
    objects, real rows upweighted) so the end-to-end volume error is a true holdout
    -- the shipped regressor trains on all objects and would be in-sample here."""
    import numpy as _np
    from src.regressor.train import (load as _load, fit as _fit, FEATURES,
                                     UE_WEIGHT, ABSTAIN_MIN_HULL, REG_DIR)
    synth = _load(os.path.join(REG_DIR, "synth_hull_data.csv"))
    ue = [r for r in _load(os.path.join(REG_DIR, "ue_hull_data.csv"))
          if r["object"] != obj]
    rows = synth + ue
    w = _np.array([1.0] * len(synth) + [float(UE_WEIGHT)] * len(ue))
    return {"model": _fit(rows, w), "features": FEATURES,
            "min_hull": ABSTAIN_MIN_HULL}


def main():
    obj = sys.argv[1] if len(sys.argv) > 1 else "Upload_5996235"
    pipe = Pipeline().load()
    # True end-to-end holdout: regressor must not have trained on this object either.
    pipe.reg = _honest_holdout_regressor(obj)
    pipe.reg_source = "holdout (proc + UE minus %s, upweighted)" % obj
    per_var = eval_object(pipe, obj)
    valid = [r for r in per_var if r["vol_pct_error"] is not None]
    ious = [r["mask_iou_mean"] for r in per_var if r["mask_iou_mean"] is not None]
    errs = [r["vol_pct_error"] for r in valid]
    summary = {
        "held_out_object": obj,
        "seg_source": pipe.seg_source, "seg_val_iou": pipe.val_iou,
        "reg_source": pipe.reg_source, "device": pipe.device,
        "mask_iou_mean": round(float(np.mean(ious)), 4) if ious else None,
        "vol_pct_error_median": round(float(np.median(errs)), 2) if errs else None,
        "vol_pct_error_max": round(float(np.max(errs)), 2) if errs else None,
        "per_variant": per_var,
    }
    if valid:
        summary["density_separation"] = density_separation(valid[0]["v_pred_cm3"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(summary, open(OUT, "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
