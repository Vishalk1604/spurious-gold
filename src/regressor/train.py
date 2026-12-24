"""Train the V_hull -> V_true correction regressor.

Target is log(V_true / V_hull): a scale-free multiplicative correction.

Data:
  - synth_hull_data.csv : procedural shapes carved through the SAME rig geometry
    and carving config as the real UE pipeline (radius, bounds, voxel, allow_miss,
    drop-occluded). Broad shape coverage (rings/washers/tori/coins/bars/...).
  - ue_hull_data.csv    : the 9 real assets x 3 variants x view-subsets, carved by
    the exact deployment pipeline. Few but real; upweighted so the correction is
    calibrated to real jewelry, with procedural filling the gaps.

Two numbers are reported:
  - proc-only -> UE      : true cold-start (model has never seen ANY real object).
  - leave-one-object-out : the HONEST generalization estimate for an UNSEEN real
    object -- for each held-out object, train on procedural + the other 8 objects.
    This is the headline UE-holdout number (deployment view count = all12).

The shipped model is fit on procedural + ALL real objects (max real coverage).
Features are crop-/yaw-invariant hull descriptors (see space_carving.shape_descriptors).
Degenerate/under-resolved hulls (v_hull < ABSTAIN_MIN_HULL) are flagged LOW
CONFIDENCE downstream instead of being given a volume.

Usage: python -m src.regressor.train
"""
import csv
import json
import os

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from src.paths import ROOT

REG_DIR = f"{ROOT}/dataset/regressor"
OUT = f"{ROOT}/runs/regressor"
FEATURES = ["v_hull_cm3", "bbox_z_cm", "bbox_horiz_min_cm", "bbox_horiz_max_cm",
            "flatness", "aspect_long", "fill_ratio", "n_views"]
TRAIN_MIN_HULL = 0.01     # cm^3; below this the hull is too degenerate to fit on
# Inference reliability floor: a 0.03 cm voxel grid discretizes a sub-0.1 cm^3 item
# (< ~4.6 mm across) to only a few thousand voxels -> >~10% volume quantization.
# Such items are reported LOW CONFIDENCE rather than given a spurious number.
ABSTAIN_MIN_HULL = 0.10
UE_WEIGHT = 60            # how strongly real rows outvote procedural in the fit
DEPLOY_SUBSET = "all12"   # the deployment view count -> headline honest metric


def gbm():
    return GradientBoostingRegressor(n_estimators=400, max_depth=3,
                                     learning_rate=0.05, subsample=0.8,
                                     random_state=0)


def load(path):
    rows = []
    for r in csv.DictReader(open(path)):
        try:
            vh = float(r["v_hull_cm3"]); vt = float(r["v_true_cm3"])
        except (KeyError, ValueError):
            continue
        if vh < TRAIN_MIN_HULL or vt <= 0:
            continue
        r["_vh"] = vh; r["_vt"] = vt
        r["_X"] = [float(r[f]) for f in FEATURES]
        r["_y"] = float(np.log(vt / vh))
        rows.append(r)
    return rows


def fit(rows, weights=None):
    X = np.array([r["_X"] for r in rows]); y = np.array([r["_y"] for r in rows])
    m = gbm(); m.fit(X, y, sample_weight=weights); return m


def _errs(rows, model, abstain_floor):
    """Return (errors on confident rows, n_abstained)."""
    errs, n_abstain = [], 0
    for r in rows:
        if r["_vh"] < abstain_floor:
            n_abstain += 1; continue
        v_est = r["_vh"] * float(np.exp(model.predict([r["_X"]])[0]))
        errs.append(abs(v_est - r["_vt"]) / r["_vt"])
    return np.array(errs), n_abstain


def _summ(errs, n_abstain, n_total):
    if len(errs) == 0:
        return {"n": n_total, "n_confident": 0, "n_abstain": n_abstain}
    return {"n": n_total, "n_confident": int(len(errs)), "n_abstain": int(n_abstain),
            "median_pct": float(round(100 * np.median(errs), 2)),
            "p90_pct": float(round(100 * np.percentile(errs, 90), 2)),
            "max_pct": float(round(100 * np.max(errs), 2))}


def leave_one_out(synth, ue, subsets, abstain_floor):
    """Honest per-object CV: train proc + other objects (UE upweighted)."""
    uf = [r for r in ue if r["subset"] in subsets]
    objs = sorted({r["object"] for r in uf})
    errs, n_abstain, per_obj = [], 0, {}
    for o in objs:
        tr = synth + [r for r in uf if r["object"] != o]
        w = np.array([1.0] * len(synth) + [float(UE_WEIGHT)] * (len(tr) - len(synth)))
        m = fit(tr, w)
        test = [r for r in uf if r["object"] == o]
        e, na = _errs(test, m, abstain_floor)
        errs += list(e); n_abstain += na
        per_obj[o] = (float(round(100 * np.median(e), 2)) if len(e) else None)
    s = _summ(np.array(errs), n_abstain, len(uf))
    s["per_object_median_pct"] = per_obj
    return s


def main():
    os.makedirs(OUT, exist_ok=True)
    synth = load(os.path.join(REG_DIR, "synth_hull_data.csv"))
    ue = load(os.path.join(REG_DIR, "ue_hull_data.csv")) \
        if os.path.exists(os.path.join(REG_DIR, "ue_hull_data.csv")) else []
    print("loaded procedural=%d rows, UE=%d rows" % (len(synth), len(ue)))

    # ---- shipped model: procedural + ALL real objects (real upweighted) --------
    allrows = synth + ue
    w = np.array([1.0] * len(synth) + [float(UE_WEIGHT)] * len(ue))
    model = fit(allrows, w)
    joblib.dump({"model": model, "features": FEATURES,
                 "min_hull": ABSTAIN_MIN_HULL, "ue_weight": UE_WEIGHT},
                os.path.join(OUT, "correction.joblib"))

    stats = {"config": {"features": FEATURES, "ue_weight": UE_WEIGHT,
                        "abstain_min_hull_cm3": ABSTAIN_MIN_HULL,
                        "train_min_hull_cm3": TRAIN_MIN_HULL,
                        "n_synth": len(synth), "n_ue": len(ue)}}

    # ---- honest metrics --------------------------------------------------------
    if ue:
        # cold start: procedural only -> UE (deployment view count)
        cold = fit(synth)
        uf = [r for r in ue if r["subset"] == DEPLOY_SUBSET]
        e, na = _errs(uf, cold, ABSTAIN_MIN_HULL)
        stats["proc_only_to_ue_%s" % DEPLOY_SUBSET] = _summ(e, na, len(uf))
        # honest holdout: leave-one-object-out
        stats["loo_%s" % DEPLOY_SUBSET] = leave_one_out(
            synth, ue, {DEPLOY_SUBSET}, ABSTAIN_MIN_HULL)
        stats["loo_all_subsets"] = leave_one_out(
            synth, ue, {"all12", "rig9", "rig5"}, ABSTAIN_MIN_HULL)

    json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))
    print("\nsaved", os.path.join(OUT, "correction.joblib"))


if __name__ == "__main__":
    main()
