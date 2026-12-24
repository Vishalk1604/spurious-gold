"""ChArUco scale/pose reference for the Spurious-Gold pipeline.

A printed ChArUco board placed under the jewelry gives us two things the
space-carving step needs:
  (a) absolute METRIC scale  -> volume comes out in real cm^3
  (b) per-shot camera POSE   -> each silhouette cone is placed correctly in world space

Uses the OpenCV >= 4.7 aruco API (cv2.aruco.CharucoBoard / CharucoDetector),
which ships in the `opencv-contrib-python` package (NOT base opencv-python).

CLI:  python -m src.charuco --out board.png   # print at 100% scale, then MEASURE a square
"""
from __future__ import annotations

import argparse
import dataclasses

import cv2
import numpy as np

ARUCO_DICT = cv2.aruco.DICT_4X4_50


@dataclasses.dataclass
class BoardSpec:
    squares_x: int = 7                 # chessboard squares horizontally
    squares_y: int = 5                 # chessboard squares vertically
    # MEASURED after printing: the 100 mm ref bar printed as 121 mm (1.21x), so the
    # nominal 20 mm squares are physically 24.2 mm. This sets the whole metric scale.
    # (Per-session overrides come from meta.board_bar_mm via web.app._board_spec.)
    square_length_mm: float = 24.2     # printed size of one square -- MEASURE after printing
    marker_length_mm: float = 18.15    # 15 mm nominal x 1.21 (does not affect pose)
    dict_id: int = ARUCO_DICT

    @property
    def square_length_m(self) -> float:
        return self.square_length_mm / 1000.0

    @property
    def marker_length_m(self) -> float:
        return self.marker_length_mm / 1000.0


def make_board(spec: BoardSpec) -> "cv2.aruco.CharucoBoard":
    dictionary = cv2.aruco.getPredefinedDictionary(spec.dict_id)
    return cv2.aruco.CharucoBoard(
        (spec.squares_x, spec.squares_y),
        spec.square_length_m,
        spec.marker_length_m,
        dictionary,
    )


def save_board_png(spec: BoardSpec, path: str, dpi: int = 300) -> None:
    """Render a print-ready board image. Print at 100% (no 'fit to page'),
    then physically measure one square and set square_length_mm to the real value."""
    board = make_board(spec)
    px_per_mm = dpi / 25.4
    w = int(round(spec.squares_x * spec.square_length_mm * px_per_mm))
    h = int(round(spec.squares_y * spec.square_length_mm * px_per_mm))
    img = board.generateImage((w, h))
    cv2.imwrite(path, img)


def get_detector(spec: BoardSpec) -> "cv2.aruco.CharucoDetector":
    return cv2.aruco.CharucoDetector(make_board(spec))


def detect_board(detector, image_bgr):
    """Return (charuco_corners, charuco_ids) or (None, None) if not found."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    charuco_corners, charuco_ids, _marker_corners, _marker_ids = detector.detectBoard(gray)
    return charuco_corners, charuco_ids


def estimate_pose(spec: BoardSpec, charuco_corners, charuco_ids, K, dist):
    """Pose of the board in CAMERA coordinates. Returns (rvec, tvec) in metres, or None."""
    if charuco_ids is None or len(charuco_ids) < 4:
        return None
    board = make_board(spec)
    obj_pts, img_pts = board.matchImagePoints(charuco_corners, charuco_ids)
    if obj_pts is None or len(obj_pts) < 4:
        return None
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist)
    return (rvec, tvec) if ok else None


def calibrate_camera(spec: BoardSpec, images_bgr, image_size):
    """Intrinsic calibration from many board views. image_size = (w, h).
    Returns (K, dist, rms_reproj_error)."""
    detector = get_detector(spec)
    board = make_board(spec)
    all_obj, all_img = [], []
    for img in images_bgr:
        cc, ci = detect_board(detector, img)
        if ci is None or len(ci) < 6:
            continue
        op, ip = board.matchImagePoints(cc, ci)
        if op is not None and len(op) >= 6:
            all_obj.append(op)
            all_img.append(ip)
    if len(all_obj) < 3:
        raise RuntimeError("Need >=3 good board views to calibrate.")
    rms, K, dist, _r, _t = cv2.calibrateCamera(all_obj, all_img, image_size, None, None)
    return K, dist, rms


def pose_to_extrinsic(rvec, tvec):
    """Convert (rvec, tvec) board-in-camera into a 4x4 world->camera matrix,
    treating the board frame as world origin."""
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec.ravel()
    return T


# ---------------------------------------------------------------------------
# Capture helpers for the phone/jig pipeline (space carving works in CENTIMETRES
# and the object rests near the board CENTRE, so we need a cm-native pose).
# ---------------------------------------------------------------------------

def make_board_cm(spec: BoardSpec) -> "cv2.aruco.CharucoBoard":
    """Same board, but its 3D object points come out in CENTIMETRES (so solvePnP's
    tvec and the world frame are cm) -- matches src/carving units. Detection is
    unaffected by the metric length; only matchImagePoints scales change."""
    dictionary = cv2.aruco.getPredefinedDictionary(spec.dict_id)
    return cv2.aruco.CharucoBoard(
        (spec.squares_x, spec.squares_y),
        spec.square_length_mm / 10.0,     # mm -> cm
        spec.marker_length_mm / 10.0,
        dictionary,
    )


def board_size_cm(spec: BoardSpec):
    """(width, height) of the printed board in cm -- the object sits near its centre."""
    return (spec.squares_x * spec.square_length_mm / 10.0,
            spec.squares_y * spec.square_length_mm / 10.0)


def fov_intrinsics(width, height, hfov_deg=65.0):
    """Approximate pinhole K from image size + assumed horizontal FOV, for when the
    phone is UNcalibrated. Good enough to run the pipeline; the real metric gate
    (A5) tells us whether per-phone calibration is required. dist assumed zero."""
    fx = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    K = np.array([[fx, 0, width / 2.0],
                  [0, fx, height / 2.0],
                  [0, 0, 1.0]], dtype=np.float64)
    return K, np.zeros((1, 5), dtype=np.float64)


def common_image_size(sizes):
    """The (w, h) most photos of a capture share; the largest one on a tie. A capture can mix
    sizes: a chat app shrinks one photo, or the phone saves one at a higher resolution."""
    sizes = [tuple(int(x) for x in s) for s in sizes]
    return max(set(sizes), key=lambda s: (sizes.count(s), s[0] * s[1]))


def intrinsics_for_size(K, ref_size, size):
    """K given for photos of ref_size -> K for a photo of `size` from the same camera, assuming
    it was resized or rotated but not cropped. Using one K for every size puts the camera at the
    wrong distance (a 1280x720 photo among 3840x2160 ones came out 1 m away instead of 0.3 m)."""
    K = np.asarray(K, np.float64)
    if tuple(size) == tuple(ref_size):
        return K
    s = max(size) / max(ref_size)
    out = K.copy()
    out[0, 0], out[1, 1] = K[0, 0] * s, K[1, 1] * s
    same_way_up = (size[0] >= size[1]) == (ref_size[0] >= ref_size[1])
    out[0, 2] = K[0, 2] * s if same_way_up else size[0] / 2.0
    out[1, 2] = K[1, 2] * s if same_way_up else size[1] / 2.0
    return out


def calibrate_focal(spec: BoardSpec, corners_ids, image_size, sizes=None):
    """Recover the phone's focal length from its own board views -- the object rests on a
    known planar target, so we don't have to GUESS the FOV (a wrong guess makes the strict
    visual hull collapse). Solves ONLY the focal (fx=fy, principal point fixed at centre,
    zero distortion): few params -> stable from the 4-8 shots a capture has.

    corners_ids: iterable of (charuco_corners, charuco_ids). image_size = (w, h).
    sizes: each photo's own (w, h) when they differ; K is returned for image_size, see
    intrinsics_for_size.
    Returns (K, dist, rms) or None if too few views / an implausible focal came out.
    """
    board = make_board_cm(spec)
    objp, imgp = [], []
    centre = np.array(image_size, np.float64) / 2.0
    for i, (cc, ci) in enumerate(corners_ids):
        if ci is None or len(ci) < 6:
            continue
        op, ip = board.matchImagePoints(cc, ci)
        if op is None or len(op) < 6:
            continue
        if sizes is not None:
            s = max(sizes[i]) / max(image_size)
            ip = (ip.reshape(-1, 2) - np.array(sizes[i], np.float64) / 2.0) / s + centre
        objp.append(op.reshape(-1, 3).astype(np.float32))
        imgp.append(ip.reshape(-1, 2).astype(np.float32))
    if len(objp) < 4:
        return None
    K0, _ = fov_intrinsics(image_size[0], image_size[1], 65.0)
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT |
             cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST |
             cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    try:
        rms, K, dist, _, _ = cv2.calibrateCamera(objp, imgp, tuple(image_size),
                                                 K0.copy(), np.zeros((1, 5)), flags=flags)
    except cv2.error:
        return None
    hfov = float(np.degrees(2 * np.arctan((image_size[0] / 2.0) / K[0, 0])))
    if not (25.0 <= hfov <= 85.0):          # implausible focal -> reject, caller uses guess
        return None
    return K, dist, float(rms)


def estimate_pose_cm(spec: BoardSpec, charuco_corners, charuco_ids, K, dist):
    """World->camera pose with the board frame as world origin, in CENTIMETRES.
    Returns (R (3x3), t (3,), n_corners) or None if the board can't be posed."""
    if charuco_ids is None or len(charuco_ids) < 4:
        return None
    board = make_board_cm(spec)
    obj_pts, img_pts = board.matchImagePoints(charuco_corners, charuco_ids)
    if obj_pts is None or len(obj_pts) < 4:
        return None
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.reshape(3), int(len(charuco_ids))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="board.png")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--squares_x", type=int, default=7)
    ap.add_argument("--squares_y", type=int, default=5)
    ap.add_argument("--square_mm", type=float, default=20.0)
    ap.add_argument("--marker_mm", type=float, default=15.0)
    args = ap.parse_args()
    spec = BoardSpec(args.squares_x, args.squares_y, args.square_mm, args.marker_mm)
    save_board_png(spec, args.out, args.dpi)
    print(f"Wrote {args.out}. Print at 100% scale, then MEASURE one square and "
          f"update square_length_mm (currently {args.square_mm} mm).")
