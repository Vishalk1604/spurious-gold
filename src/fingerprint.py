"""Item fingerprint + re-verification (attacks custody-substitution fraud, family 2).

At origination we ENROLL a pledged item: run the normal Lumina scan and store a compact,
pose-invariant "fingerprint" (predicted volume + weight + hull shape descriptors [+ colour]).
At revaluation / audit we RE-SCAN and MATCH against the stored fingerprint:

    MATCH        -> same item, still in custody
    MISMATCH     -> volume/weight/shape differ -> substituted / swapped
    INCONCLUSIVE -> near tolerance -> re-scan

This turns the 90-day quarterly-revaluation window (sir's doc) into a same-day check, and
reuses everything the pipeline already computes -- no new capture hardware.

CLI:
  python -m src.fingerprint enroll <render_or_capture_dir> [--weight G] [--out fp.json]
  python -m src.fingerprint verify <fp.json> <render_or_capture_dir> [--weight G]
  python -m src.fingerprint selftest      # cross-checks the synthetic v2 renders
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np

from src.carving.space_carving import View, estimate_volume
from src.paths import ROOT

BOUNDS_MIN, BOUNDS_MAX, VOXEL, ALLOW_MISS = [-3, -3, 0], [3, 3, 3], 0.03, 1
REG = f"{ROOT}/runs/regressor/correction.joblib"
SHAPE = ["bbox_z_cm", "bbox_horiz_min_cm", "bbox_horiz_max_cm", "fill_ratio", "flatness", "aspect_long"]

# tolerances: (match-below, mismatch-above)
VOL_TOL = (0.10, 0.22)          # relative
WEIGHT_TOL = (0.15, 0.50)       # grams absolute
SHAPE_TOL = (0.15, 0.35)        # mean relative over SHAPE features


def _carve_dir(d):
    """Carve a render/capture dir with a cameras.json + mask files -> (v_hull, descriptors)."""
    cams = json.load(open(os.path.join(d, "cameras.json")))
    views = []
    for e in cams:
        mp = os.path.join(d, os.path.basename(e.get("mask", "")))
        if not os.path.exists(mp):
            continue
        m = cv2.imread(mp, 0) > 127
        if not m.any():
            continue
        views.append(View(K=np.array(e["K"]), R=np.array(e["R"]), t=np.array(e["t"]), mask=m))
    if len(views) < 3:
        raise RuntimeError(f"{d}: <3 usable masks")
    return estimate_volume(views, BOUNDS_MIN, BOUNDS_MAX, VOXEL, allow_miss=ALLOW_MISS)


def _corrected_volume(desc):
    import joblib
    reg = joblib.load(REG)
    vh = float(desc.get("v_hull_cm3", 0.0))
    if vh < reg.get("min_hull", 0.1):
        return None
    row = np.array([[float(desc.get(f, 0.0)) for f in reg["features"]]])
    return float(vh * np.exp(reg["model"].predict(row)[0]))


def make_fingerprint(volume_cm3, desc, weight_g=None, color_lab=None, name=None):
    fp = {"name": name, "volume_cm3": None if volume_cm3 is None else round(volume_cm3, 4),
          "weight_g": float(weight_g) if weight_g else None,
          "shape": {k: round(float(desc.get(k, 0.0)), 4) for k in SHAPE}}
    if color_lab is not None:
        fp["color_lab"] = [round(float(c), 2) for c in color_lab]
    return fp


def fingerprint_from_dir(d, weight_g=None, name=None):
    vh, desc, _ = _carve_dir(d)
    return make_fingerprint(_corrected_volume(desc), desc, weight_g, name=name or os.path.basename(d.rstrip("/\\")))


def match(ref, new):
    ev = []

    def rel(a, b):
        return abs(a - b) / max(abs(b), 1e-9)

    def classify(delta, tol):
        return "MATCH" if delta < tol[0] else "MISMATCH" if delta > tol[1] else "INCONCLUSIVE"

    votes = []
    # volume (primary)
    if ref.get("volume_cm3") and new.get("volume_cm3"):
        d = rel(new["volume_cm3"], ref["volume_cm3"])
        c = classify(d, VOL_TOL)
        votes.append(("primary", c))
        ev.append({"feature": "volume_cm3", "ref": ref["volume_cm3"], "new": new["volume_cm3"],
                   "delta": f"{100*d:.1f}%", "verdict": c})
    # weight (primary if both present)
    if ref.get("weight_g") and new.get("weight_g"):
        d = abs(new["weight_g"] - ref["weight_g"])
        c = classify(d, WEIGHT_TOL)
        votes.append(("primary", c))
        ev.append({"feature": "weight_g", "ref": ref["weight_g"], "new": new["weight_g"],
                   "delta": f"{d:.3f} g", "verdict": c})
    # shape (corroboration, averaged)
    sref, snew = ref.get("shape", {}), new.get("shape", {})
    sd = [rel(snew[k], sref[k]) for k in SHAPE if k in sref and k in snew and sref[k]]
    if sd:
        d = float(np.mean(sd))
        c = classify(d, SHAPE_TOL)
        votes.append(("corrob", c))
        ev.append({"feature": "shape(mean)", "ref": "-", "new": "-", "delta": f"{100*d:.1f}%", "verdict": c})

    prim = [c for kind, c in votes if kind == "primary"]
    allv = [c for _, c in votes]
    if "MISMATCH" in prim or allv.count("MISMATCH") >= 2:
        status = "MISMATCH"
    elif prim and all(c == "MATCH" for c in prim) and "MISMATCH" not in allv:
        status = "MATCH"
    elif not prim and allv and all(c == "MATCH" for c in allv):
        status = "MATCH"
    else:
        status = "INCONCLUSIVE"
    return {"status": status, "evidence": ev}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("enroll"); e.add_argument("dir"); e.add_argument("--weight", type=float)
    e.add_argument("--out", default=None)
    v = sub.add_parser("verify"); v.add_argument("fp"); v.add_argument("dir"); v.add_argument("--weight", type=float)
    sub.add_parser("selftest")
    a = ap.parse_args()

    if a.cmd == "enroll":
        fp = fingerprint_from_dir(a.dir, weight_g=a.weight)
        out = a.out or os.path.join(a.dir, "fingerprint.json")
        json.dump(fp, open(out, "w"), indent=2)
        print("enrolled", fp["name"], "vol", fp["volume_cm3"], "-> ", out)
    elif a.cmd == "verify":
        ref = json.load(open(a.fp))
        new = fingerprint_from_dir(a.dir, weight_g=a.weight)
        r = match(ref, new)
        print(f"\n{r['status']}  ({ref.get('name')} vs {new.get('name')})")
        for x in r["evidence"]:
            print(f"   {x['feature']:14s} ref {x['ref']}  new {x['new']}  Δ {x['delta']}  -> {x['verdict']}")
    else:  # selftest on the synthetic v2 renders (enroll var0, verify all)
        base = f"{ROOT}/dataset/renders"
        objs = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(base + "/*/var0"))
        fps = {}
        for o in objs:
            d = os.path.join(base, o, "var0")
            try:
                fps[o] = fingerprint_from_dir(d, name=o)
            except Exception as ex:
                print("skip", o, ex)
        keys = [o for o in fps if fps[o]["volume_cm3"]]
        print("enrolled:", ", ".join(f"{o}({fps[o]['volume_cm3']})" for o in keys))
        print("\nre-scan var1 vs each enrolled var0 (diagonal should MATCH, off-diagonal MISMATCH):")
        hdr = "                 " + " ".join(f"{o[:8]:>9s}" for o in keys)
        print(hdr)
        for o in keys:
            d1 = os.path.join(base, o, "var1")
            try:
                new = fingerprint_from_dir(d1, name=o + "/var1")
            except Exception:
                continue
            row = []
            for r in keys:
                row.append(match(fps[r], new)["status"][:9])
            print(f"{o[:16]:16s} " + " ".join(f"{c:>9s}" for c in row))


if __name__ == "__main__":
    main()
