"""Camera rig math for the Spurious-Gold UE render session.

Coordinate conventions
----------------------
UE world: LEFT-handed, X forward, Y right, Z up, units cm. UE camera looks down
its local +X, with +Y right, +Z up.

OpenCV world (what space_carving.py consumes): RIGHT-handed, board plane z=0,
+z up. We obtain it from UE world by flipping Y:  (x, y, z)_ue -> (x, -y, z)_cv.
This keeps the board plane (z=0) and up (+z) identical while fixing handedness.

OpenCV camera: looks +z_cam, x_cam right, y_cam DOWN.
Projection of world point X:  Xc = R @ X + t ; pixel = K @ Xc ; (u,v)=(Xc0,Xc1)/Xc2.

UNITS: everything here is in CENTIMETRES (t, bounds). NOTE: space_carving.py's
docstring says metres and its shape_descriptors() multiplies hull volume by 1e6
(m^3->cm^3). With cm inputs, carve() geometry is correct and hull_volume() returns
cm^3 directly -- the CV side must NOT re-apply the m->cm factors. See README_UNITS.
"""
from __future__ import annotations
import numpy as np

D2R = np.pi / 180.0


def ue_basis(pitch_deg, yaw_deg, roll_deg=0.0):
    """UE camera forward/right/up unit vectors in UE world (left-handed)."""
    P, Y, R = pitch_deg * D2R, yaw_deg * D2R, roll_deg * D2R
    CP, SP = np.cos(P), np.sin(P)
    CY, SY = np.cos(Y), np.sin(Y)
    CR, SR = np.cos(R), np.sin(R)
    fwd = np.array([CP * CY, CP * SY, SP])
    right = np.array([SR * SP * CY - CR * SY, SR * SP * SY + CR * CY, -SR * CP])
    up = np.array([-(CR * SP * CY + SR * SY), CY * SR - CR * SP * SY, CR * CP])
    return fwd, right, up


def yflip(v):
    v = np.asarray(v, float)
    return np.array([v[0], -v[1], v[2]])


def ue_pose_to_opencv(location_ue, pitch, yaw, roll=0.0):
    """UE camera (location cm + rotator deg) -> OpenCV world->camera (R, t cm).

    World frame is the Y-flipped (right-handed) UE world.
    """
    fwd, right, up = ue_basis(pitch, yaw, roll)
    C = yflip(location_ue)
    z_cam = yflip(fwd)            # forward
    x_cam = yflip(right)          # right
    y_cam = -yflip(up)            # down (UE up flipped)
    # Re-orthonormalise defensively.
    z_cam = z_cam / np.linalg.norm(z_cam)
    x_cam = x_cam / np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    y_cam = y_cam / np.linalg.norm(y_cam)
    x_cam = np.cross(y_cam, z_cam)
    R = np.stack([x_cam, y_cam, z_cam], axis=0)   # rows = world->cam
    t = -R @ C
    return R, t


def K_from_fov(fov_deg_h, width, height):
    """Intrinsics for a horizontal-FOV camera, square pixels."""
    fx = (width / 2.0) / np.tan(0.5 * fov_deg_h * D2R)
    fy = fx
    cx, cy = width / 2.0, height / 2.0
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def K_centercrop_resize(K, src_w, src_h, out=1024):
    """Adjust K for a centered square crop (min(W,H)) then resize to out x out."""
    side = min(src_w, src_h)
    x0 = (src_w - side) / 2.0
    y0 = (src_h - side) / 2.0
    Kc = K.copy()
    Kc[0, 2] -= x0
    Kc[1, 2] -= y0
    s = out / float(side)
    Kc[0, :] *= s
    Kc[1, :] *= s
    return Kc


def project(X, R, t, K):
    X = np.asarray(X, float).reshape(-1, 3)
    Xc = X @ R.T + t.reshape(1, 3)
    uvw = Xc @ K.T
    uv = uvw[:, :2] / uvw[:, 2:3]
    return uv, Xc[:, 2]


def look_at_rotator(cam_xyz, target_xyz):
    """UE (pitch,yaw,roll=0) so a UE camera at cam_xyz looks at target_xyz."""
    d = np.asarray(target_xyz, float) - np.asarray(cam_xyz, float)
    yaw = np.degrees(np.arctan2(d[1], d[0]))
    pitch = np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))
    return pitch, yaw, 0.0


def build_rig(p_look, radius, elevations_az):
    """elevations_az: list of (elev_deg, az_deg). Returns list of dicts."""
    p_look = np.asarray(p_look, float)
    cams = []
    for i, (el, az) in enumerate(elevations_az):
        elr, azr = el * D2R, az * D2R
        offset = radius * np.array([np.cos(elr) * np.cos(azr),
                                    np.cos(elr) * np.sin(azr),
                                    np.sin(elr)])
        C = p_look + offset
        pitch, yaw, roll = look_at_rotator(C, p_look)
        cams.append({"name": "view_%02d" % i, "loc": C.tolist(),
                     "pitch": pitch, "yaw": yaw, "roll": roll,
                     "elev": el, "az": az})
    return cams


# Standard 9-camera rig layout.
RIG_LAYOUT = [
    (90, 0),                                   # 0: nadir top-down
    (45, 0), (45, 90), (45, 180), (45, 270),   # 1-4: 45 deg ring
    (18, 45), (18, 135), (18, 225), (18, 315), # 5-8: low ring, offset 45
]


if __name__ == "__main__":
    # SELF-TEST against the already-captured 45-deg probe:
    # pose loc=(10.606,0,12.643) pitch=-45 yaw=180, native 664x856, FOV 90.
    R, t = ue_pose_to_opencv([10.606, 0, 12.643], -45, 180, 0)
    K = K_from_fov(90, 664, 856)
    centroid = [0, 0, 2.037]
    origin = [0, 0, 0]
    off_x = [2.0, 0, 2.037]   # +2cm along world X from centroid
    for name, P in [("centroid", centroid), ("origin", origin), ("+Xoff", off_x)]:
        uv, z = project(P, R, t, K)
        print("%-9s -> px=(%.1f, %.1f)  depth=%.2f cm" % (name, uv[0, 0], uv[0, 1], z[0]))
    print("image center = (332, 428)")
    print("R=\n", np.round(R, 4))
    print("t=", np.round(t, 3))
    print("det(R)=", round(float(np.linalg.det(R)), 6))
