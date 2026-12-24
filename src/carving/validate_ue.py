"""Carve every UE render set and compare V_hull against ground-truth volume.

Also writes dataset/regressor/ue_hull_data.csv with one row per (object, variant,
view-subset) -- training/eval rows for the V_hull -> V_true correction regressor.

Usage: python -m src.carving.validate_ue
"""
import csv, glob, json, os, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.carving.space_carving import View, estimate_volume
from src.paths import ROOT

RENDERS = f"{ROOT}/dataset/renders"
OUT_CSV = f"{ROOT}/dataset/regressor/ue_hull_data.csv"
VOXEL = 0.03          # cm
BOUNDS_MIN, BOUNDS_MAX = [-3, -3, 0], [3, 3, 3]
# Carving policy (shared with gen_regressor_data + web/pipeline): an occluded view
# renders an EMPTY mask (softbox/wall block the object at box centre). An empty mask
# carries no silhouette constraint, so we DROP it entirely rather than "allow_miss"
# it, then carve strict-ish (allow_miss=1) on the surviving good views.
ALLOW_MISS = 1
DILATE_PX = 0         # masks from the lifted pass are clean; no dilation
# view-count ablation subsets (indices into the 12-view rig)
SUBSETS = {
    "all12": list(range(12)),
    "rig9": [0, 1, 2, 3, 4, 8, 9, 10, 11],       # nadir + 4x45 + 4x18
    "rig5": [0, 1, 2, 3, 4],                     # nadir + 4x45
}


def load_views(d, indices):
    cams = json.load(open(os.path.join(d, "cameras.json")))
    views = []
    for i in indices:
        e = cams[i]
        m = cv2.imread(os.path.join(d, e["mask"]), 0) > 127
        if not m.any():            # occluded view -> empty mask -> no constraint; drop
            continue
        if DILATE_PX:
            m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8),
                           iterations=DILATE_PX).astype(bool)
        views.append(View(K=np.array(e["K"]), R=np.array(e["R"]),
                          t=np.array(e["t"]), mask=m))
    return views


def main():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    rows = []
    print("%-18s %-5s %-6s %9s %9s %7s" % ("object", "var", "subset", "V_hull", "V_true", "ratio"))
    for meta_path in sorted(glob.glob(os.path.join(RENDERS, "*", "var*", "meta.json"))):
        d = os.path.dirname(meta_path)
        meta = json.load(open(meta_path))
        vtrue = meta.get("volume_cm3")
        if not vtrue:
            continue
        for sub_name, idx in SUBSETS.items():
            views = load_views(d, idx)
            if len(views) < 3:                 # too few good views to define a hull
                continue
            vh, desc, _ = estimate_volume(views, BOUNDS_MIN, BOUNDS_MAX, VOXEL,
                                          allow_miss=ALLOW_MISS)
            row = {"object": meta["asset"], "variant": meta["variant"],
                   "subset": sub_name, "v_true_cm3": vtrue, **desc}
            rows.append(row)
            print("%-18s %-5s %-6s %9.4f %9.4f %7.3f" %
                  (meta["asset"], meta["variant"], sub_name, vh, vtrue,
                   vh / vtrue if vtrue else 0))
    keys = sorted({k for r in rows for k in r})
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("\nwrote %s (%d rows)" % (OUT_CSV, len(rows)))


if __name__ == "__main__":
    main()
