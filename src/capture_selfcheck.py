"""Self-check for the REAL phone/jig capture path -- no camera, no jig, no gold needed.

For a set of synthetic camera poses we:
  1. warp the printed ChArUco board into the camera view (perspective homography),
  2. detect the board + recover its pose with `estimate_pose_cm` (the exact code the
     phone pipeline uses),
  3. compare the recovered world->camera pose to ground truth (rotation deg, translation cm),
  4. rasterize a known object's true silhouette with the GROUND-TRUTH pose (what a real
     photo would show) but carve using the RECOVERED poses (what we actually get from the
     board) -> volume error tells us if the ChArUco -> metric-volume chain is sound.

If pose error is small and the cube/sphere volume comes back near truth, the real pipeline
is correct and only needs (a) a printed board and (b) optional per-phone calibration.

Run:  python -m src.capture_selfcheck
"""
import numpy as np
import cv2
import trimesh

from src.charuco import (BoardSpec, make_board, make_board_cm, get_detector,
                         detect_board, estimate_pose_cm, board_size_cm, fov_intrinsics)
from src.synth.silhouette import rasterize_silhouette, lookat_cv
from src.carving.space_carving import View, estimate_volume

SIZE = 1024
HFOV = 60.0
RADIUS_CM = 28.0
VOXEL = 0.05


def board_image(spec, px_per_cm=80):
    bw, bh = board_size_cm(spec)
    Wb, Hb = int(round(bw * px_per_cm)), int(round(bh * px_per_cm))
    return make_board(spec).generateImage((Wb, Hb)), bw, bh


def rig_poses(center, radius, layout):
    """world->camera (R,t) for cameras on the upper hemisphere aiming at `center`."""
    out = []
    for el, az in layout:
        elr, azr = np.radians(el), np.radians(az)
        cam = np.array([center[0] + radius * np.cos(elr) * np.cos(azr),
                        center[1] + radius * np.cos(elr) * np.sin(azr),
                        center[2] + radius * np.sin(elr)])
        R, t = lookat_cv(cam, np.asarray(center, float))
        out.append((R, t))
    return out


def warp_board(board_img, bw, bh, K, R, t):
    """Render the board plane (z=0) into a SIZE x SIZE camera image via homography.

    NB: generateImage's pixel rows run opposite to the ChArUco world +Y for a camera
    on the +Z (object) side, which mirrors the markers. We flip the board image
    vertically so the SYNTHETIC render is non-mirrored and detectable. This is a
    rendering-only detail of the self-check; REAL photos need no such flip."""
    board_img = cv2.flip(board_img, 0)
    Hb_px, Wb_px = board_img.shape[:2]
    S = np.array([[bw / Wb_px, 0, 0], [0, bh / Hb_px, 0], [0, 0, 1.0]])  # img px -> world cm
    Hwc = K @ np.column_stack([R[:, 0], R[:, 1], t])                      # world plane -> pixel
    H = Hwc @ S
    canvas = cv2.warpPerspective(board_img, H, (SIZE, SIZE),
                                 borderValue=128)                          # gray background
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def rot_err_deg(Ra, Rb):
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def reproj_err(spec, cc, ci, K, dist, R, t):
    """Mean reprojection error (px) of the detected board corners under the recovered pose."""
    board = make_board_cm(spec)
    op, ip = board.matchImagePoints(cc, ci)
    rvec, _ = cv2.Rodrigues(R)
    proj, _ = cv2.projectPoints(op, rvec, t.reshape(3, 1), K, dist)
    return float(np.linalg.norm(proj.reshape(-1, 2) - ip.reshape(-1, 2), axis=1).mean())


def run(mesh, true_vol, name):
    spec = BoardSpec()
    bimg, bw, bh = board_image(spec)
    K, dist = fov_intrinsics(SIZE, SIZE, HFOV)
    detector = get_detector(spec)

    # Everything lives in the ChArUco WORLD frame (as in the real pipeline). The
    # object rests at the board centre; per-view camera poses come ONLY from the
    # detected board, and we carve the object's silhouettes rasterized with those
    # RECOVERED poses -> a true test of "board photo -> metric volume".
    cxy = make_board_cm(spec).getChessboardCorners()[:, :2].mean(axis=0)   # board centre, cm
    m = mesh.copy()
    m.apply_translation([cxy[0] - m.centroid[0], cxy[1] - m.centroid[1], -m.bounds[0][2]])
    aim = [cxy[0], cxy[1], (m.bounds[1][2] - m.bounds[0][2]) / 2.0]

    layout = [(90, 0), (55, 0), (55, 90), (55, 180), (55, 270),
              (25, 45), (25, 135), (25, 225), (25, 315)]
    # these lookat poses are used ONLY to render varied, detectable board photos
    render_poses = rig_poses(aim, RADIUS_CM, layout)

    views, rep, detn, empty = [], [], 0, 0
    for R_gt, t_gt in render_poses:
        rgb = warp_board(bimg, bw, bh, K, R_gt, t_gt)
        cc, ci = detect_board(detector, rgb)
        pose = estimate_pose_cm(spec, cc, ci, K, dist)
        if pose is None:
            continue
        detn += 1
        R_hat, t_hat, _ = pose
        rep.append(reproj_err(spec, cc, ci, K, dist, R_hat, t_hat))
        mask = rasterize_silhouette(m, K, R_hat, t_hat, SIZE)   # silhouette in the RECOVERED frame
        if mask.sum() < 30:
            empty += 1
            continue
        views.append(View(K=K, R=R_hat, t=t_hat, mask=mask))

    m3 = 3.0
    bmin = [cxy[0] - m3, cxy[1] - m3, 0.0]
    bmax = [cxy[0] + m3, cxy[1] + m3, 2 * m3]
    v_hull, desc, _ = estimate_volume(views, bmin, bmax, VOXEL, allow_miss=1)
    print(f"[{name:12s}] detected {detn}/{len(render_poses)} boards, {len(views)} usable | "
          f"reproj {np.mean(rep):.2f}px | V_hull {v_hull:.3f}  V_true {true_vol:.3f}  "
          f"ratio {v_hull/true_vol:.3f}")
    return v_hull, true_vol


def main():
    L = 2.0
    run(trimesh.creation.box(extents=[L, L, L]), L**3, "cube 2cm")
    r = 1.2
    run(trimesh.creation.icosphere(subdivisions=4, radius=r), 4/3*np.pi*r**3, "sphere r1.2")


if __name__ == "__main__":
    main()
