"""Create/refresh a meta.json template in each dataset/real/<obj>/ folder for manual entry.

Preserves any values already filled in. Fill weight_g, declared_karat, board_bar_mm.
Run:  python -m src.make_real_meta
"""
import glob
import json
import os

from src.paths import ROOT

BASE = f"{ROOT}/dataset/real"
IMG = (".jpg", ".jpeg", ".png", ".webp")


def norm_karat(v):
    """Accept 22, '22', '22k', '22K' -> '22K' (the form KARAT_DENSITY expects)."""
    if v in (None, ""):
        return None
    s = str(v).strip().upper().replace("KT", "K").replace("CARAT", "K").replace("K", "")
    try:
        return f"{int(float(s))}K"
    except ValueError:
        return str(v)


def main():
    for d in sorted(glob.glob(os.path.join(BASE, "*"))):
        if not os.path.isdir(d):
            continue
        obj = os.path.basename(d)
        imgs = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(d, "*")))
                if p.lower().endswith(IMG)]
        mp = os.path.join(d, "meta.json")
        old = json.load(open(mp)) if os.path.exists(mp) else {}
        meta = {
            "_instructions": ("FILL weight_g (net gold, grams), declared_karat (e.g. '22K'), "
                              "board_bar_mm (measure your printed 100 mm bar once, e.g. 100 or 123). "
                              "has_stone stays false (all solid gold)."),
            "object": obj,
            "weight_g": old.get("weight_g"),
            "declared_karat": norm_karat(old.get("declared_karat")),
            "board_bar_mm": old.get("board_bar_mm"),
            "has_stone": False,
            "n_views": len(imgs),
            "images": imgs,
            "notes": old.get("notes", ""),
        }
        json.dump(meta, open(mp, "w"), indent=2)
        print(f"{obj:4s} -> {len(imgs)} views, meta.json {'updated' if old else 'created'}")


if __name__ == "__main__":
    main()
