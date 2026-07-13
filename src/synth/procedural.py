"""Procedural jewelry-like shapes with exact analytic-ish volumes (via trimesh).

Shape families roughly match pledged-gold items: band rings / washers, coins,
bars, tori (bangles), ellipsoid pendants, hex nuts. Each generator returns a
watertight trimesh whose .volume is the ground-truth label (cm units).
Random smooth deformations keep watertightness; volume is recomputed after.
"""
import numpy as np
import trimesh


def _deform(mesh, rng, strength=0.06):
    """Smooth low-frequency vertex deformation (keeps watertightness)."""
    v = mesh.vertices.copy()
    c = v.mean(axis=0)
    ext = max(v.max(axis=0).ptp() if hasattr(v.max(axis=0), 'ptp') else 1.0, 1e-6)
    ext = float(np.max(v.max(axis=0) - v.min(axis=0)))
    for _ in range(rng.integers(1, 3)):
        axis = rng.integers(0, 3)
        freq = rng.uniform(0.5, 2.0) * np.pi / max(ext, 1e-6)
        phase = rng.uniform(0, 2 * np.pi)
        amp = strength * ext * rng.uniform(0.3, 1.0)
        other = (axis + rng.integers(1, 3)) % 3
        v[:, axis] += amp * np.sin(freq * (v[:, other] - c[other]) + phase)
    mesh.vertices = v
    return mesh


def band_ring(rng):
    r_out = rng.uniform(0.7, 1.4)
    r_in = r_out - rng.uniform(0.08, 0.3)
    h = rng.uniform(0.2, 0.9)
    return trimesh.creation.annulus(r_min=r_in, r_max=r_out, height=h, sections=96)


def coin(rng):
    r = rng.uniform(0.6, 1.6)
    h = rng.uniform(0.1, 0.35)
    return trimesh.creation.cylinder(radius=r, height=h, sections=96)


def bar(rng):
    return trimesh.creation.box(extents=[rng.uniform(1.0, 3.0),
                                         rng.uniform(0.6, 1.6),
                                         rng.uniform(0.15, 0.8)])


def torus_bangle(rng):
    R = rng.uniform(0.8, 1.6)
    r = rng.uniform(0.08, 0.35)          # thinner tube -> bigger hole -> higher ratio
    m = trimesh.creation.torus(major_radius=R, minor_radius=r,
                               major_sections=96, minor_sections=32)
    return m


def pendant(rng):
    m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    s = [rng.uniform(0.5, 1.4), rng.uniform(0.5, 1.4), rng.uniform(0.15, 0.5)]
    m.apply_scale(s)
    return m


def hex_nut(rng):
    r = rng.uniform(0.5, 1.0)
    h = rng.uniform(0.3, 0.8)
    return trimesh.creation.cylinder(radius=r, height=h, sections=6)


FAMILIES = [band_ring, coin, bar, torus_bangle, pendant, hex_nut]


def rest_pose(mesh):
    """Rotate so the smallest bbox axis is vertical, ground bottom at z=0."""
    ext = mesh.extents
    order = int(np.argmin(ext))
    if order == 0:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(
            np.pi / 2, [0, 1, 0]))
    elif order == 1:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(
            np.pi / 2, [1, 0, 0]))
    lo = mesh.bounds[0]
    hi = mesh.bounds[1]
    mesh.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    return mesh


def random_shape(rng, deform=True):
    fam = FAMILIES[rng.integers(0, len(FAMILIES))]
    m = fam(rng)
    if deform and rng.random() < 0.7:
        m = _deform(m, rng)
    # global scale so max extent is 0.8 - 4 cm (jewelry range)
    target = rng.uniform(0.8, 4.0)
    m.apply_scale(target / float(np.max(m.extents)))
    m = rest_pose(m)
    # random yaw
    m.apply_transform(trimesh.transformations.rotation_matrix(
        rng.uniform(0, 2 * np.pi), [0, 0, 1]))
    lo, hi = m.bounds
    m.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, 0])
    return m, fam.__name__
