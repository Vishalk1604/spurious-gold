"""Silhouette-based space carving (visual hull) -> metric volume.

Given N calibrated views (intrinsics K, world->camera rotation R and translation t,
and a binary object silhouette mask), we keep every voxel whose projection lands
inside the silhouette in ALL views. The surviving voxels are the visual hull; their
total volume is V_hull.

Conventions (OpenCV):
  - World frame = the ChArUco board frame (board plane = z=0, +z up off the board).
  - Camera looks along +z_cam, x_cam right, y_cam down.
  - Projection of a world point X:  Xc = R @ X + t ;  pixel = K @ Xc  (then /w).

V_hull systematically OVER-estimates true volume (concavities are invisible). A learned
correction maps V_hull + shape descriptors -> V_true (see plan.md, trained on UE data).
"""
from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass
class View:
    K: np.ndarray        # (3,3) intrinsics, pixels
    R: np.ndarray        # (3,3) world->camera rotation
    t: np.ndarray        # (3,)  world->camera translation, CENTIMETRES
    mask: np.ndarray     # (H,W) bool, True = object


class VoxelGrid:
    """Axis-aligned voxel grid in world (board) coordinates, CENTIMETRES."""

    def __init__(self, bounds_min, bounds_max, voxel_size: float):
        self.voxel_size = float(voxel_size)
        self.bounds_min = np.asarray(bounds_min, dtype=float)
        self.bounds_max = np.asarray(bounds_max, dtype=float)
        self.dims = np.ceil((self.bounds_max - self.bounds_min) / self.voxel_size).astype(int)
        self.dims = np.maximum(self.dims, 1)
        axes = [self.bounds_min[d] + (np.arange(self.dims[d]) + 0.5) * self.voxel_size
                for d in range(3)]
        gx, gy, gz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        self.centers = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)  # (N,3)
        self.occupied = np.ones(self.centers.shape[0], dtype=bool)

    @property
    def voxel_volume(self) -> float:
        return self.voxel_size ** 3


def project(points_world: np.ndarray, view: View):
    """Project (N,3) world points. Returns (px, py, z)."""
    Xc = points_world @ view.R.T + view.t.reshape(1, 3)      # (N,3) camera coords
    uvw = Xc @ view.K.T                                       # (N,3) homogeneous pixels
    z = Xc[:, 2]
    safe = np.where(np.abs(uvw[:, 2]) < 1e-12, 1e-12, uvw[:, 2])
    px = uvw[:, 0] / safe
    py = uvw[:, 1] / safe
    return px, py, z


def carve(grid: VoxelGrid, views, allow_miss: int = 0) -> np.ndarray:
    """Intersect the silhouette cones. Mutates grid.occupied, returns it.

    allow_miss: a voxel survives if it lands inside the silhouette in at least
    (n_views - allow_miss) views. 0 = strict visual hull. 1 is more robust for
    thin objects whose anti-aliased masks erode by a pixel per view.
    """
    hits = np.zeros(grid.occupied.shape[0], dtype=np.int32)
    for v in views:
        px, py, z = project(grid.centers, v)
        H, W = v.mask.shape
        u = np.round(px).astype(np.int64)
        w = np.round(py).astype(np.int64)
        in_front = z > 1e-9
        in_bounds = in_front & (u >= 0) & (u < W) & (w >= 0) & (w < H)
        inside = np.zeros(hits.shape[0], dtype=bool)
        idx = np.nonzero(in_bounds)[0]
        inside[idx] = v.mask[w[idx], u[idx]]
        hits += inside
    grid.occupied &= hits >= (len(views) - int(allow_miss))
    return grid.occupied


def hull_volume(grid: VoxelGrid) -> float:
    return float(grid.occupied.sum()) * grid.voxel_volume


def shape_descriptors(grid: VoxelGrid, views=None) -> dict:
    """Features for the V_hull -> V_true correction regressor."""
    occ_pts = grid.centers[grid.occupied]
    if occ_pts.shape[0] == 0:
        return {"n_voxels": 0, "v_hull_cm3": 0.0}
    extent = occ_pts.max(axis=0) - occ_pts.min(axis=0) + grid.voxel_size
    bbox_vol = float(np.prod(extent))
    v_hull = hull_volume(grid)
    # crop-/yaw-invariant descriptors: vertical extent is z (rests on z=0), the two
    # horizontal extents are orientation-arbitrary (random yaw) so we sort them.
    hz = float(extent[2])
    h_sorted = np.sort(np.asarray(extent[:2], float))       # [horiz_min, horiz_max]
    desc = {
        "n_voxels": int(grid.occupied.sum()),
        "v_hull_cm3": v_hull,                               # grid is in cm
        "bbox_x_cm": float(extent[0]),
        "bbox_y_cm": float(extent[1]),
        "bbox_z_cm": hz,
        "bbox_horiz_min_cm": float(h_sorted[0]),
        "bbox_horiz_max_cm": float(h_sorted[1]),
        "flatness": hz / max(float(h_sorted[1]), 1e-6),     # tall vs flat
        "aspect_long": float(h_sorted[1]) / max(float(h_sorted[0]), 1e-6),  # elongation
        "fill_ratio": float(v_hull / bbox_vol) if bbox_vol > 0 else 0.0,
        "voxel_size_cm": grid.voxel_size,
    }
    if views is not None:
        areas = [float(v.mask.sum()) for v in views]
        desc["n_views"] = len(views)
        desc["silhouette_area_mean_px"] = float(np.mean(areas))
        desc["silhouette_area_std_px"] = float(np.std(areas))
    return desc


def view_geometry(views, center_xy=(0.0, 0.0)) -> dict:
    """Capture-geometry features for the freehand correction regressor + coverage check.
    Camera centre C = -R^T t (world/board frame, cm). Returns:
      max_elev_deg  -- highest camera elevation (90 = straight above; low = no top view)
      azim_gap_deg  -- largest circular gap between SIDE-view azimuths (elev < 70);
                       360 if fewer than 2 side views. Big gap = one-sided coverage.
    """
    elevs, azims = [], []
    for v in views:
        C = -v.R.T @ v.t.reshape(3)
        dx, dy, dz = C[0] - center_xy[0], C[1] - center_xy[1], C[2]
        elevs.append(np.degrees(np.arctan2(dz, np.hypot(dx, dy) + 1e-9)))
        azims.append(np.degrees(np.arctan2(dy, dx)))
    if not elevs:
        return {"max_elev_deg": 0.0, "azim_gap_deg": 360.0}
    side = sorted(a % 360.0 for a, e in zip(azims, elevs) if e < 70.0)
    if len(side) < 2:
        gap = 360.0
    else:
        gaps = [side[i + 1] - side[i] for i in range(len(side) - 1)]
        gaps.append(360.0 - side[-1] + side[0])
        gap = max(gaps)
    return {"max_elev_deg": float(max(elevs)), "azim_gap_deg": float(gap)}


def orient_above(views, center_xy):
    """Resolve the planar-board pose ambiguity.

    A ChArUco board is planar, so solvePnP has a two-fold (mirror) ambiguity in the
    board normal. When it returns the flipped solution the recovered cameras sit BELOW
    the board (camera-centre z < 0) and the object's visual hull lands at z < 0 --
    outside any z>=0 carving volume, so the strict intersection collapses to nothing.

    If the cameras are below the board we rotate the world 180 deg about the board X
    axis (F = diag(1,-1,-1), a PROPER rotation, det=+1 -> no mirroring/chirality change)
    so the cameras and the object resting on the board are at z > 0. The image
    projections are unchanged. Returns (views, center_xy); both unchanged if upright.
    """
    if not views:
        return views, center_xy
    Cz = [float((-v.R.T @ v.t.reshape(3))[2]) for v in views]
    if np.median(Cz) >= 0:
        return views, center_xy
    F = np.diag([1.0, -1.0, -1.0])
    flipped = [View(K=v.K, R=v.R @ F, t=v.t, mask=v.mask) for v in views]
    return flipped, (center_xy[0], -center_xy[1])


def estimate_volume(views, bounds_min, bounds_max, voxel_size: float, allow_miss: int = 0):
    """Convenience: build grid, carve, return (v_hull_cm3, descriptors, grid)."""
    grid = VoxelGrid(bounds_min, bounds_max, voxel_size)
    carve(grid, views, allow_miss=allow_miss)
    desc = shape_descriptors(grid, views)
    return desc["v_hull_cm3"], desc, grid
