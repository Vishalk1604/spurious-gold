# -*- coding: utf-8 -*-
"""Search for a lower novel-object volume error: compare model families under honest
leave-one-real-object-out. Key hypothesis: with only 12 real objects the 10-feature GBM
overfits, and a simpler v_hull-driven law generalizes better."""
import csv
import numpy as np
from sklearn.linear_model import LinearRegression, HuberRegressor
from sklearn.ensemble import RandomForestRegressor

from src.regressor.train import gbm
from src.paths import ROOT

PRIOR = f"{ROOT}/dataset/regressor/capture_hull_data.csv"
REAL = f"{ROOT}/dataset/regressor/real_gold_hull_data.csv"
FEATS10 = ["v_hull_cm3", "bbox_z_cm", "bbox_horiz_min_cm", "bbox_horiz_max_cm", "flatness",
           "aspect_long", "fill_ratio", "n_views", "max_elev_deg", "azim_gap_deg"]


def load(path):
    out = []
    for r in csv.DictReader(open(path)):
        try:
            vh, vt = float(r["v_hull_cm3"]), float(r["v_true_cm3"])
        except (KeyError, ValueError):
            continue
        if vh <= 0 or vt <= 0:
            continue
        r["_vh"], r["_vt"], r["_lr"] = vh, vt, float(np.log(vt / vh))
        out.append(r)
    return out


prior, real = load(PRIOR), load(REAL)


def feat(r, cols):
    return [float(r.get(c, 0.0)) for c in cols]


def loo(make_model, cols, use_prior, wprior=1.0, wreal=20.0, loglog=False):
    """Leave-one-real-object-out. loglog=True -> predict log(v_true) from log(v_hull)+cols."""
    errs = {}
    for o in sorted({r["object"] for r in real}):
        tr = [r for r in real if r["object"] != o] + (prior if use_prior else [])
        te = [r for r in real if r["object"] == o][0]
        if loglog:
            X = np.array([[np.log(r["_vh"])] + feat(r, cols) for r in tr])
            y = np.array([np.log(r["_vt"]) for r in tr])
        else:
            X = np.array([feat(r, cols) for r in tr]); y = np.array([r["_lr"] for r in tr])
        w = np.array([(wreal if r in real else wprior) for r in tr])
        m = make_model()
        try:
            m.fit(X, y, sample_weight=w)
        except TypeError:
            m.fit(X, y)
        if loglog:
            xt = np.array([[np.log(te["_vh"])] + feat(te, cols)])
            v = float(np.exp(m.predict(xt)[0]))
        else:
            xt = np.array([feat(te, cols)])
            v = te["_vh"] * float(np.exp(m.predict(xt)[0]))
        errs[o] = abs(v - te["_vt"]) / te["_vt"]
    e = np.array(list(errs.values()))
    return e, errs


def rep(name, e):
    print(f"  {name:44s} median {100*np.median(e):5.1f}%  mean {100*np.mean(e):5.1f}%  "
          f"p90 {100*np.percentile(e,90):5.1f}%  >25%: {int((e>0.25).sum())}/12")


print("=== finalists (leave-one-real-object-out) ===")
e,_ = loo(gbm, FEATS10, True);                                    rep("GBM 10-feat + prior (BASELINE)", e)
F3 = ["v_hull_cm3", "fill_ratio", "flatness"]
eg, errg = loo(gbm, F3, True);                                    rep("GBM 3-feat(vhull,fill,flat) + prior", eg)
e,_ = loo(gbm, ["v_hull_cm3","fill_ratio"], True);                rep("GBM 2-feat(vhull,fill) + prior", e)
e,_ = loo(gbm, ["v_hull_cm3","fill_ratio","n_views"], True);      rep("GBM 3-feat(vhull,fill,nviews)+prior", e)
ep, errp = loo(LinearRegression, [], False, loglog=True);         rep("power law, real only", ep)

# ENSEMBLE + confidence gating: predict with power-law AND GBM-3feat; their disagreement is a
# label-free confidence signal. Abstain (LOW CONFIDENCE) when they diverge -> the honest
# accuracy on the CONFIDENT majority is what an appraiser would actually rely on.
def ensemble_gate(thresh):
    conf_e, ab = [], 0
    for o in sorted({r["object"] for r in real}):
        te = [r for r in real if r["object"] == o][0]
        # power law (real only)
        trp = [r for r in real if r["object"] != o]
        mp = LinearRegression().fit(np.array([[np.log(r["_vh"])] for r in trp]),
                                    np.array([np.log(r["_vt"]) for r in trp]))
        vp = float(np.exp(mp.predict([[np.log(te["_vh"])]])[0]))
        # gbm 3-feat + prior
        trg = [r for r in real if r["object"] != o] + prior
        Xg = np.array([feat(r, F3) for r in trg]); yg = np.array([r["_lr"] for r in trg])
        wg = np.array([(20.0 if r in real else 1.0) for r in trg])
        mg = gbm(); mg.fit(Xg, yg, sample_weight=wg)
        vg = te["_vh"] * float(np.exp(mg.predict([feat(te, F3)])[0]))
        disagree = abs(vp - vg) / max(vp, vg)
        v = 0.5 * (vp + vg)
        if disagree > thresh:
            ab += 1
        else:
            conf_e.append(abs(v - te["_vt"]) / te["_vt"])
    ce = np.array(conf_e)
    print(f"  ensemble+gate(disagree>{thresh:.0%}): confident {len(ce)}/12  "
          f"median {100*np.median(ce):.1f}%  mean {100*np.mean(ce):.1f}%  max {100*np.max(ce):.1f}%")

print("\n=== ensemble + confidence gating ===")
for t in (0.25, 0.35, 0.45):
    ensemble_gate(t)

print("\n=== per-object (GBM 3-feat + prior) ===")
for o in sorted(errg): print(f"  {o}: {100*errg[o]:.0f}%")
