"""Compute lay-flat (natural rest) orientation + grounded/centered placement for
each gold object, one per grid box. Emits a JSON spec of actors to spawn."""
import sys, json
import numpy as np
sys.path.insert(0, "dataset/tools")
import rig

# asset, label, local bbox (min,max), grid box center (cx,cy), yaw variety deg
OBJECTS = [
    ("/Game/GoldAssets/model_main",      "model_main",      (-0.9914,-0.2724,0.0),    (1.2532,0.2724,4.0746),  (0,0),     10),
    ("/Game/GoldAssets/RingInfinity",    "RingInfinity",    (-0.2842,-0.8711,0.2383), (0.2953,-0.4708,1.4828), (-60,60),  35),
    ("/Game/GoldAssets/A_16",            "A_16",            (-1.1855,-1.1335,0.0432), (1.2142,1.2768,0.5797),  (0,60),   -20),
    ("/Game/GoldAssets/Model_00",        "Model_00",        (-0.3005,-0.1521,0.0),    (0.3439,0.1521,1.2077),  (60,60),   50),
    ("/Game/GoldAssets/Obj_Mesh",        "Obj_Mesh",        (-0.9059,-1.4820,0.0),    (0.7462,1.0180,0.4425),  (-60,0),  -40),
    ("/Game/GoldAssets/Ornamental_Ring", "Ornamental_Ring", (-1.1007,-0.4000,0.0),    (1.1008,0.4000,2.1999),  (60,0),    20),
    ("/Game/GoldAssets/Key_STL",         "Key_STL",         (-0.5090,-1.1770,0.0250), (0.4556,1.6223,0.2250),  (-60,-60),-55),
    ("/Game/GoldAssets/Upload_4617313",  "Upload_4617313",  (-1.0800,-0.3000,0.0),    (1.0800,0.3000,2.3056),  (0,-60),   30),
    ("/Game/GoldAssets/Upload_5996235",  "Upload_5996235",  (-1.0084,-0.6017,0.0),    (1.0271,0.6129,2.0350),  (60,-60),  65),
]

def corners(lmin, lmax):
    return np.array([[x, y, z] for x in (lmin[0], lmax[0])
                     for y in (lmin[1], lmax[1]) for z in (lmin[2], lmax[2])])

def Mof(P, Y, R):
    fwd, right, up = rig.ue_basis(P, Y, R)
    return np.stack([fwd, right, up], axis=1)   # columns = world dirs of local X,Y,Z

def best_flat(lmin, lmax):
    """Pick the base euler (Z/Y/X vertical) that lays the object flattest."""
    C = corners(lmin, lmax)
    cands = [(0, 0, 0), (0, 0, 90), (90, 0, 0)]   # Z-up, Y-up, X-up
    best = None
    for e in cands:
        w = C @ Mof(*e).T
        h = w[:, 2].max() - w[:, 2].min()
        if best is None or h < best[0]:
            best = (h, e)
    return best[1], best[0]

spec = []
print("%-16s %-10s base   final(P,Y,R)        height  loc" % ("label", "cell"))
for asset, label, lmin, lmax, (cx, cy), yawv in OBJECTS:
    (P, Yb, R), h = best_flat(lmin, lmax)
    Yf = Yb + yawv
    M = Mof(P, Yf, R)
    w = corners(lmin, lmax) @ M.T            # rotated local corners (no translation)
    loc = [cx - 0.5 * (w[:, 0].min() + w[:, 0].max()),
           cy - 0.5 * (w[:, 1].min() + w[:, 1].max()),
           -w[:, 2].min()]
    spec.append({"asset": asset, "label": label,
                 "loc": [round(v, 4) for v in loc],
                 "rot": [P, Yf, R], "cell": [cx, cy], "height_cm": round(h, 3)})
    print("%-16s %-10s %-6s (%4d,%4d,%4d)   %.3f  (%.2f,%.2f,%.2f)" %
          (label, "(%d,%d)" % (cx, cy), (P, Yb, R), P, Yf, R, h, *loc))

json.dump(spec, open("dataset/renders/_layout_spec.json", "w"), indent=1)
print("\nwrote _layout_spec.json")
