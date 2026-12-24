"""Fit the phone-capture volume correction on the 12 REAL gold objects.

Rows: the 12 weighed pieces carved from real phone photos with the shipped segmentation model
(dataset/regressor/real_gold_hull_data.csv, from carve_real --seg); true volume = weight /
nominal density.

Model: log(V_true / V_hull) = a + b log(V_hull) + c log(flatness). Three numbers, because twelve
pieces cannot support more. The gradient-boosted version this replaces scored 7.75% median on
one set of masks but 15-19% on masks that differ only by a pixel or so at the edge; this one
stays at 9-10% on all of them.

Honest metric = leave-one-real-object-out: each piece is predicted by a fit on the other 11.
Stability = the same metric with 1% random error added to the hull measurements.

Saves runs/regressor/correction_capture.joblib (the phone deploy path loads it).
Run:  python -m src.regressor.train_real_regressor
"""
import csv
import json
import os

import joblib
import numpy as np

from src.regressor.loglinear import LogLinear
from src.regressor.train import gbm, TRAIN_MIN_HULL, ABSTAIN_MIN_HULL
from src.paths import ROOT

FEATURES = ["v_hull_cm3", "flatness"]

REG = f"{ROOT}/dataset/regressor"
PRIOR_CSV = os.path.join(REG, "capture_hull_data.csv")
REAL_CSV = os.path.join(REG, "real_gold_hull_data.csv")
OUT = f"{ROOT}/runs/regressor/correction_capture.joblib"
STATS = f"{ROOT}/runs/regressor/stats_real_capture.json"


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


def fit(rows):
    return LogLinear().fit([r["_X"] for r in rows], [r["_y"] for r in rows])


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
            "mean_pct": round(float(100 * np.mean(e)), 2),
            "p90_pct": round(float(100 * np.percentile(e, 90)), 2),
            "max_pct": round(float(100 * np.max(e)), 2)}


def loo(real):
    """Leave-one-real-object-out."""
    alle, na_t, per = [], 0, {}
    for r in real:
        e, na = errs([r], fit([q for q in real if q is not r]))
        alle += list(e); na_t += na
        per[r["object"]] = round(float(100 * e[0]), 1) if len(e) else None
    s = summ(np.array(alle), na_t, len(real))
    s["per_object_pct"] = per
    return s


def jitter(real, rel, rng):
    """The same pieces with a random relative error on every hull measurement."""
    out = []
    for r in real:
        x = np.array(r["_X"]) * (1 + rel * rng.standard_normal(len(FEATURES)))
        out.append(dict(r, _X=list(x), _vh=x[0], _y=float(np.log(r["_vt"] / x[0]))))
    return out


def main():
    prior = load(PRIOR_CSV)
    real = load(REAL_CSV)
    print(f"synthetic rows {len(prior)} | real-gold objects {len(real)}")

    # how well synthetic shapes alone predict real gold: the bar a synthetic-only model must beat
    g = gbm().fit(np.array([r["_X"] for r in prior]), np.array([r["_y"] for r in prior]))
    cold_s = summ(*errs(real, g), len(real))
    print("synthetic only -> real:", json.dumps(cold_s))

    best = loo(real)
    print("leave-one-real-object-out:", json.dumps(best, indent=2))
    rng = np.random.default_rng(0)
    runs = [loo(jitter(real, 0.01, rng)) for _ in range(50)]
    stab = {k: [round(float(np.percentile([r[k] for r in runs], q)), 2) for q in (5, 50, 95)]
            for k in ("median_pct", "mean_pct", "p90_pct")}
    print("with 1% measurement noise (5th, 50th, 95th percentile):", json.dumps(stab))

    model = fit(real)
    fitted = summ(*errs(real, model), len(real))
    print("on the pieces it was fitted to:", json.dumps(fitted))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "min_hull": ABSTAIN_MIN_HULL,
                 "geometry": "freehand_capture_real", "n_real": len(real)}, OUT)
    json.dump({"n_real": len(real), "features": FEATURES, "loo_best": best,
               "loo_with_1pct_noise": stab, "fitted": fitted,
               "cold_start_prior_to_real": cold_s}, open(STATS, "w"), indent=2)
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
