"""Exact silhouette rasterization of a mesh under a pinhole camera (cv2 fill).

A silhouette is the union of all projected triangles -- no z-buffer needed.
Cameras use the project convention of space_carving (OpenCV, cm units).
"""
import cv2
import numpy as np


def rasterize_silhouette(mesh, K, R, t, size=1024):
    V = np.asarray(mesh.vertices, dtype=np.float64)
    Xc = V @ R.T + t.reshape(1, 3)
    z = Xc[:, 2]
    if (z <= 1e-6).any():          # behind camera -> clip whole faces later
        pass
    uvw = Xc @ K.T
    uv = uvw[:, :2] / np.maximum(uvw[:, 2:3], 1e-9)
    F = np.asarray(mesh.faces)
    # drop faces with any vertex behind the camera
    ok = (z[F] > 1e-6).all(axis=1)
    tris = uv[F[ok]].astype(np.int32)          # (M,3,2)
    mask = np.zeros((size, size), np.uint8)
    # NB: one fillPoly call with all triangles uses the even-odd rule, so
    # overlapping triangles XOR-cancel. Fill per triangle (fills OR together).
    for tri in tris:
        cv2.fillConvexPoly(mask, tri, 1)
    return mask.astype(bool)


def rig_views(aim, radius, fov_deg, size=1024,
              layout=((89.9, 0), (45, 0), (45, 90), (45, 180), (45, 270),
                      (30, 60), (30, 180), (30, 300),
                      (18, 45), (18, 135), (18, 225), (18, 315))):
    """Camera (K, R, t) list for the standard rig in board frame (z=0 plane)."""
    fx = (size / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    K = np.array([[fx, 0, size / 2.0], [0, fx, size / 2.0], [0, 0, 1.0]])
    out = []
    for el, az in layout:
        elr, azr = np.radians(el), np.radians(az)
        c = np.array([aim[0] + radius * np.cos(elr) * np.cos(azr),
                      aim[1] + radius * np.cos(elr) * np.sin(azr),
                      aim[2] + radius * np.sin(elr)])
        R, t = lookat_cv(c, np.asarray(aim, float))
        out.append((K.copy(), R, t))
    return out


def lookat_cv(cam_pos, target, up=(0, 0, 1)):
    """OpenCV world->camera extrinsics for a camera at cam_pos looking at target."""
    z = target - cam_pos
    z = z / np.linalg.norm(z)
    upv = np.asarray(up, float)
    x = np.cross(z, upv)
    n = np.linalg.norm(x)
    if n < 1e-8:                     # looking straight down/up
        x = np.array([1.0, 0.0, 0.0])
    else:
        x = x / n
    y = np.cross(z, x)
    y = y / np.linalg.norm(y)
    R = np.stack([x, y, z], axis=0)
    t = -R @ cam_pos
    return R, t
