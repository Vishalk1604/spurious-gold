"""Fit the volume-correction regressor for the PHONE-CAPTURE geometry.

Trains on dataset/regressor/capture_hull_data.csv (procedural + real assets carved in the
6-view board-relative rig; see src/synth/gen_capture_data.py) and saves
runs/regressor/correction_capture.joblib, which run_images_charuco loads for the phone path.

Honest number = leave-one-real-object-out (procedural + the other real assets predict the
held-out one). The v2 UE regressor is left untouched for the render demo.

Run:  python -m src.regressor.train_capture
"""
import csv
import json
import os

import joblib
import numpy as np

from src.regressor.train import (FEATURES as BASE_FEATURES, gbm, TRAIN_MIN_HULL,
                                 ABSTAIN_MIN_HULL, UE_WEIGHT)

# + capture-geometry features so the correction ADAPTS to freehand view distributions
FEATURES = BASE_FEATURES + ["max_elev_deg", "azim_gap_deg"]

DATA = "E:/Spurious-Gold/dataset/regressor/capture_hull_data.csv"
OUT = "E:/Spurious-Gold/runs/regressor/correction_capture.joblib"
STATS = "E:/Spurious-Gold/runs/regressor/stats_capture.json"


def load(path):
    rows = []
    for r in csv.DictReader(open(path)):
        try:
            vh, vt = float(r["v_hull_cm3"]), float(r["v_true_cm3"])
        except (KeyError, ValueError):
            continue
        if vh < TRAIN_MIN_HULL or vt <= 0:
            continue
        r["_vh"], r["_vt"] = vh, vt
        r["_X"] = [float(r.get(f, 0.0)) for f in FEATURES]
        r["_y"] = float(np.log(vt / vh))
        rows.append(r)
    return rows


def fit(rows, w=None):
    m = gbm()
    m.fit(np.array([r["_X"] for r in rows]), np.array([r["_y"] for r in rows]), sample_weight=w)
    return m


def errs(rows, model, floor=ABSTAIN_MIN_HULL):
    e, na = [], 0
    for r in rows:
        if r["_vh"] < floor:
            na += 1; continue
        v = r["_vh"] * float(np.exp(model.predict([r["_X"]])[0]))
        e.append(abs(v - r["_vt"]) / r["_vt"])
    return np.array(e), na


def summ(e, na, n):
    if not len(e):
        return {"n": n, "n_confident": 0, "n_abstain": na}
    return {"n": n, "n_confident": int(len(e)), "n_abstain": int(na),
            "median_pct": round(float(100 * np.median(e)), 2),
            "p90_pct": round(float(100 * np.percentile(e, 90)), 2),
            "max_pct": round(float(100 * np.max(e)), 2)}


def main():
    rows = load(DATA)
    proc = [r for r in rows if r["object"].startswith("proc_")]
    real = [r for r in rows if r["object"].startswith("real_")]
    print(f"loaded {len(rows)} rows: procedural {len(proc)}, real {len(real)}")

    # shipped capture model = procedural + all real (real upweighted)
    allrows = proc + real
    w = np.array([1.0] * len(proc) + [float(UE_WEIGHT)] * len(real))
    model = fit(allrows, w)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "min_hull": ABSTAIN_MIN_HULL,
                 "geometry": "freehand_capture_randomized"}, OUT)

    stats = {"n_proc": len(proc), "n_real": len(real), "features": FEATURES}
    # cold start: procedural only -> real assets
    cold = fit(proc)
    e, na = errs(real, cold)
    stats["proc_only_to_real"] = summ(e, na, len(real))
    # honest: leave-one-real-object-out
    objs = sorted({r["object"] for r in real})
    alle, na_t, per = [], 0, {}
    for o in objs:
        tr = proc + [r for r in real if r["object"] != o]
        ww = np.array([1.0] * len(proc) + [float(UE_WEIGHT)] * (len(tr) - len(proc)))
        m = fit(tr, ww)
        te = [r for r in real if r["object"] == o]
        e, na = errs(te, m)
        alle += list(e); na_t += na
        per[o] = round(float(100 * np.median(e)), 1) if len(e) else None
    stats["loo_real"] = summ(np.array(alle), na_t, len(real))
    stats["loo_real"]["per_object_median_pct"] = per

    json.dump(stats, open(STATS, "w"), indent=2)
    print(json.dumps(stats, indent=2))
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
