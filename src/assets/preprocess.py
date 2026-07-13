"""Preprocess downloaded jewelry meshes into a clean, labeled asset library.

For each mesh in an input folder it:
  1. loads it (STL / OBJ / PLY / GLB / GLTF ... via trimesh),
  2. normalizes units to centimetres (jewelry STLs are almost always in mm),
  3. checks watertightness and attempts a light repair,
  4. computes the EXACT volume (cm^3) -- the ground-truth label for density,
     falling back to a voxel estimate if the mesh can't be made watertight,
  5. optionally drops the mesh so its base sits on z=0 (it "rests" on the board),
  6. exports a clean OBJ + a volume.json sidecar that the UE render step reads.

Run:
  python -m src.assets.preprocess --in E:\\downloads\\jewelry --out E:\\Spurious-Gold\\assets
  python -m src.assets.preprocess --in ring.stl --out assets --assume-units cm   # if already cm

NOTE: a Cuban chain / any chain or filigree will report watertight=False or a wildly
high fill, and its visual-hull volume is unreliable -- keep those out of the v1 set.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import trimesh

MESH_EXTS = {".stl", ".obj", ".ply", ".glb", ".gltf", ".off", ".3mf"}

# Plausible real-world size of a single jewelry piece, in cm (longest bbox edge).
SANE_MIN_CM, SANE_MAX_CM = 0.5, 12.0


def _as_single_mesh(obj) -> trimesh.Trimesh:
    """trimesh.load may return a Scene (multi-part). Flatten to one mesh."""
    if isinstance(obj, trimesh.Scene):
        if len(obj.geometry) == 0:
            raise ValueError("empty scene")
        return trimesh.util.concatenate(tuple(obj.geometry.values()))
    return obj


def _light_repair(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    # Each step is best-effort: a failure on a messy mesh must not abort the asset.
    for op in (lambda m: m.merge_vertices(),
               lambda m: m.update_faces(m.unique_faces()),
               lambda m: m.remove_infinite_values(),
               lambda m: m.update_faces(m.nondegenerate_faces())):
        try:
            op(mesh)
        except Exception:
            pass
    try:
        trimesh.repair.fix_normals(mesh)
    except Exception:
        pass
    # Only attempt hole-filling when actually needed (it can blow up on clean meshes).
    if not mesh.is_watertight:
        try:
            trimesh.repair.fill_holes(mesh)
        except Exception:
            pass
    # Strong repair for still-broken meshes (e.g. the coin): MeshFix -> watertight solid.
    if not mesh.is_watertight:
        try:
            import pymeshfix
            v, f = pymeshfix.clean_from_arrays(mesh.vertices, mesh.faces)
            fixed = trimesh.Trimesh(vertices=v, faces=f, process=True)
            if fixed.is_watertight and abs(fixed.volume) > 0:
                mesh = fixed
        except Exception:
            pass
    return mesh


def _scale_to_cm(mesh: trimesh.Trimesh, assume_units: str) -> float:
    """Return the scale factor applied (mesh is modified in place)."""
    factor = {"mm": 0.1, "cm": 1.0, "m": 100.0}[assume_units]
    if factor != 1.0:
        mesh.apply_scale(factor)
    return factor


def _volume_cm3(mesh: trimesh.Trimesh, voxel_pitch_cm: float):
    """Exact volume if watertight; otherwise progressively cruder estimates.
    Returns (volume_cm3, method)."""
    if mesh.is_watertight and abs(mesh.volume) > 0:
        return float(abs(mesh.volume)), "exact"
    try:                                              # filled voxel grid
        vox = mesh.voxelized(pitch=voxel_pitch_cm).fill()
        return float(vox.volume), "voxel_estimate"
    except Exception:
        pass
    v = abs(float(mesh.volume))                       # divergence integral (ok if near-closed)
    if v > 0:
        return v, "integral_estimate"
    try:                                              # last resort: convex hull (over-estimates)
        return float(abs(mesh.convex_hull.volume)), "hull_estimate"
    except Exception:
        return 0.0, "failed"


def process_one(path: pathlib.Path, out_dir: pathlib.Path, assume_units: str,
                drop_to_floor: bool, voxel_pitch_cm: float,
                auto_normalize_cm: float = 0.0) -> dict:
    mesh = _as_single_mesh(trimesh.load(path, force="mesh"))
    scale = _scale_to_cm(mesh, assume_units)
    mesh = _light_repair(mesh)

    bbox_cm = (mesh.bounds[1] - mesh.bounds[0])
    longest = float(bbox_cm.max())

    # Downloaded models have unreliable units. If size is out of the sane jewelry band,
    # rescale to a realistic longest edge (synthetic data: assigned size is fine).
    normalized = False
    if auto_normalize_cm > 0 and not (SANE_MIN_CM <= longest <= SANE_MAX_CM) and longest > 0:
        f2 = auto_normalize_cm / longest
        mesh.apply_scale(f2)
        scale *= f2
        normalized = True
        bbox_cm = (mesh.bounds[1] - mesh.bounds[0])
        longest = float(bbox_cm.max())

    if drop_to_floor:
        mesh.apply_translation([-mesh.centroid[0], -mesh.centroid[1], -mesh.bounds[0][2]])

    vol_cm3, method = _volume_cm3(mesh, voxel_pitch_cm)

    name = path.stem
    out_obj = out_dir / f"{name}.obj"
    mesh.export(out_obj)

    record = {
        "name": name,
        "source_file": path.name,
        "scale_to_cm": scale,
        "assume_units": assume_units,
        "normalized": normalized,
        "watertight": bool(mesh.is_watertight),
        "volume_cm3": round(vol_cm3, 4),
        "volume_method": method,
        "bbox_cm": [round(float(b), 3) for b in bbox_cm],
        "longest_edge_cm": round(longest, 3),
        "n_faces": int(len(mesh.faces)),
        "clean_obj": str(out_obj),
        "scale_warning": not (SANE_MIN_CM <= longest <= SANE_MAX_CM),
    }
    with open(out_dir / f"{name}.volume.json", "w") as f:
        json.dump(record, f, indent=2)
    return record


def main():
    try:                                  # avoid cp1252 crashes on non-ASCII filenames
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="mesh file or folder")
    ap.add_argument("--out", required=True, help="output asset library folder")
    ap.add_argument("--assume-units", choices=["mm", "cm", "m"], default="mm")
    ap.add_argument("--no-drop", action="store_true", help="do not rest the mesh on z=0")
    ap.add_argument("--voxel-pitch-cm", type=float, default=0.02,
                    help="voxel size for the non-watertight volume fallback")
    ap.add_argument("--auto-normalize-cm", type=float, default=0.0,
                    help="rescale out-of-range assets so longest edge = this many cm (0 = off)")
    args = ap.parse_args()

    inp = pathlib.Path(args.inp)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = [inp] if inp.is_file() else [p for p in sorted(inp.rglob("*"))
                                         if p.suffix.lower() in MESH_EXTS]
    if not files:
        print(f"No meshes found in {inp}")
        return

    print(f"{'asset':28s} {'vol_cm3':>9s} {'method':>14s} {'water':>6s} "
          f"{'longest_cm':>10s} {'flag':>5s}")
    print("-" * 78)
    for p in files:
        try:
            r = process_one(p, out_dir, args.assume_units, not args.no_drop,
                            args.voxel_pitch_cm, args.auto_normalize_cm)
            if r["normalized"]:
                flag = "NORM"
            elif r["scale_warning"]:
                flag = "SCALE?"
            elif not r["watertight"]:
                flag = "CHAIN?"
            else:
                flag = ""
            print(f"{r['name'][:28]:28s} {r['volume_cm3']:9.3f} {r['volume_method']:>14s} "
                  f"{str(r['watertight']):>6s} {r['longest_edge_cm']:10.2f} {flag:>5s}")
        except Exception as e:
            print(f"{p.name[:28]:28s}  ERROR: {e}")
    print(f"\nWrote clean OBJ + volume.json per asset to {out_dir}")
    print("Flags: SCALE? = size looks wrong (re-check --assume-units); "
          "CHAIN?/not-watertight = volume is a voxel estimate, keep out of v1.")


if __name__ == "__main__":
    main()
