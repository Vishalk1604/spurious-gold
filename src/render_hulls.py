# -*- coding: utf-8 -*-
"""Render smooth marching-cubes hulls of several real objects to a comparison sheet, so we
can pick the best-looking hero for the demo. Also saves per-object PNGs + obj 06's mesh JSON
for the website home voxel. Run:  python -m src.render_hulls"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from src.charuco import BoardSpec
from src.regressor.carve_real import NOMINAL_DENSITY
from web.pipeline import Pipeline, run_images_charuco
from src.paths import ROOT

OBJS = ["06", "12", "08", "04", "01", "05", "10", "09"]
OUT = f"{ROOT}/web/static/real"


def spec_for(bar):
    return BoardSpec(square_length_mm=20 * float(bar) / 100, marker_length_mm=15 * float(bar) / 100)


def draw(hm, ax, title):
    V = np.array(hm["vertices"], float); F = np.array(hm["faces"], int)
    tris = V[F]
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)
    light = np.array([0.4, 0.5, 0.78]); light /= np.linalg.norm(light)
    bright = 0.32 + 0.68 * np.clip(nrm @ light, 0, 1)
    gold = np.array([0.87, 0.63, 0.18])
    cols = np.clip(bright[:, None] * gold[None, :], 0, 1)
    pc = Poly3DCollection(tris, facecolors=np.c_[cols, np.ones(len(cols))], edgecolors="none")
    ax.add_collection3d(pc)
    r = float(np.abs(V).max()) * 1.05
    ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r)
    ax.set_box_aspect((1, 1, 1)); ax.axis("off")
    ax.set_title(title, color="#e9ecf1", fontsize=10)
    ax.view_init(elev=24, azim=40)


def main():
    pipe = Pipeline().load()
    fig = plt.figure(figsize=(16, 8), facecolor="#0b0c10")
    for i, o in enumerate(OBJS):
        folder = f"dataset/real/{o}"; meta = json.load(open(folder + "/meta.json"))
        imgs = [p for p in sorted(glob.glob(folder + "/*"))
                if not os.path.basename(p).startswith("mask_")
                and p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        res = run_images_charuco(pipe, imgs, weight_g=meta["weight_g"],
                                 declared_karat=meta["declared_karat"],
                                 spec=spec_for(meta["board_bar_mm"]))
        hm = res.get("hull_mesh")
        vt = meta["weight_g"] / NOMINAL_DENSITY[meta["declared_karat"]]
        vp = res.get("predicted_volume_cm3") or 0.0
        err = abs(vp - vt) / vt * 100
        ax = fig.add_subplot(2, 4, i + 1, projection="3d", facecolor="#0b0c10")
        title = f"obj {o} · {meta['weight_g']}g {meta['declared_karat']} · vol err {err:.1f}%"
        if hm:
            draw(hm, ax, title + f"\n{hm['n_tri']} tri @ {hm.get('voxel')}cm")
            json.dump(hm, open(os.path.join(OUT, f"hull_{o}.json"), "w"))
        else:
            ax.set_title(title + "\n(no mesh)", color="#ef5b5b", fontsize=10); ax.axis("off")
        print(f"obj {o}: {'mesh '+str(hm['n_tri'])+' tri @ '+str(hm.get('voxel'))+'cm' if hm else 'NO MESH'}"
              f" | pred {vp:.3f} true {vt:.3f} err {err:.1f}%")
    plt.tight_layout()
    cmp = os.path.join(OUT, "hull_compare.png")
    plt.savefig(cmp, dpi=95, facecolor="#0b0c10", bbox_inches="tight")
    print("\nsaved", cmp)


if __name__ == "__main__":
    main()
