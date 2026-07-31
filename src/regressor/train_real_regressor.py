"""Anchor the phone-capture volume-correction regressor on the 12 REAL gold objects.

Training rows:
  - PRIOR  : procedural + synthetic-real shapes carved through the freehand rig
             (dataset/regressor/capture_hull_data.csv) -- broad shape coverage.
  - ANCHOR : the 12 real gold objects carved from real phone photos + hand masks,
             true volume = weight / nominal_density (dataset/regressor/real_gold_hull_data.csv).

Target is log(V_true / V_hull) -- a scale-free multiplicative correction on the hull.

Honest metric = leave-one-real-gold-object-out: for each held-out object, train on the
prior + the other 11 real objects, predict the held-out one. That is the number a NEW,
unseen real object would see. We sweep the anchor weight and ship the best.

Saves runs/regressor/correction_capture.joblib (the phone deploy path loads it).
Run:  python -m src.regressor.train_real_regressor
"""
import csv
import json
import os

import joblib
import numpy as np

from src.regressor.train import gbm, TRAIN_MIN_HULL, ABSTAIN_MIN_HULL

# Only 12 real objects -> a 10-feature model overfits and generalizes at ~13% median /
# 18% mean. A compact 3-feature set (size + compactness + tall-vs-flat) is the honest
# sweet spot: ~10% median / ~13% mean, tail cut from 3 to 1 object >25% (see
# src/regressor/experiment.py). v_true tracks v_hull near-monotonically; fill_ratio and
# flatness resolve compact-vs-thin. More features only fit noise until we have more objects.
FEATURES = ["v_hull_cm3", "fill_ratio", "flatness"]

REG = "E:/Spurious-Gold/dataset/regressor"
PRIOR_CSV = os.path.join(REG, "capture_hull_data.csv")
REAL_CSV = os.path.join(REG, "real_gold_hull_data.csv")
OUT = "E:/Spurious-Gold/runs/regressor/correction_capture.joblib"
STATS = "E:/Spurious-Gold/runs/regressor/stats_real_capture.json"
WEIGHTS = [5, 10, 15, 20, 30, 50]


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
            "mean_pct": round(float(100 * np.mean(e)), 2),
            "p90_pct": round(float(100 * np.percentile(e, 90)), 2),
            "max_pct": round(float(100 * np.max(e)), 2)}


def loo(prior, real, weight):
    """Leave-one-real-object-out with a given anchor weight."""
    objs = sorted({r["object"] for r in real})
    alle, na_t, per = [], 0, {}
    for o in objs:
        tr = prior + [r for r in real if r["object"] != o]
        w = np.array([1.0] * len(prior) + [float(weight)] * (len(tr) - len(prior)))
        m = fit(tr, w)
        te = [r for r in real if r["object"] == o]
        e, na = errs(te, m)
        alle += list(e); na_t += na
        per[o] = round(float(100 * e[0]), 1) if len(e) else None
    s = summ(np.array(alle), na_t, len(real))
    s["per_object_pct"] = per
    return s


def main():
    prior = load(PRIOR_CSV)
    real = load(REAL_CSV)
    print(f"prior rows {len(prior)} | real-gold objects {len(real)}")

    # cold start: prior only -> real (how well synthetic alone predicts real gold)
    cold = fit(prior)
    e, na = errs(real, cold)
    cold_s = summ(e, na, len(real))
    print("cold-start (prior only -> real):", json.dumps(cold_s))

    # sweep anchor weight on the honest leave-one-real-object-out CV
    sweep = {}
    for w in WEIGHTS:
        s = loo(prior, real, w)
        sweep[w] = s
        print(f"anchor_weight={w:>3}  LOO median {s.get('median_pct')}%  "
              f"mean {s.get('mean_pct')}%  p90 {s.get('p90_pct')}%")
    best_w = min(WEIGHTS, key=lambda w: sweep[w].get("median_pct", 1e9))
    print(f"\nbest anchor weight = {best_w} (lowest LOO median)")

    # shipped model: prior + ALL real objects at the best weight
    allrows = prior + real
    w = np.array([1.0] * len(prior) + [float(best_w)] * len(real))
    model = fit(allrows, w)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "min_hull": ABSTAIN_MIN_HULL,
                 "geometry": "freehand_capture_real_anchored",
                 "anchor_weight": best_w, "n_real": len(real)}, OUT)

    stats = {"n_prior": len(prior), "n_real": len(real), "features": FEATURES,
             "cold_start_prior_to_real": cold_s, "best_anchor_weight": best_w,
             "loo_best": sweep[best_w],
             "loo_sweep": {w: {k: sweep[w][k] for k in ("median_pct", "mean_pct", "p90_pct")}
                           for w in WEIGHTS}}
    json.dump(stats, open(STATS, "w"), indent=2)
    print("\nHONEST leave-one-real-object-out @ best weight:")
    print(json.dumps(sweep[best_w], indent=2))
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
