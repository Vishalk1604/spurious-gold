"""Pack a flat piece's display mesh small enough for the public website.

Geometry is the display mesh (src/recon/display_mesh.py), thinned. Faces that look up take the
photo shot from most directly above as their texture. The rim, which low photos see only in
reflections, and the underside, which no photo sees, get one plain gold tone from that texture.

Writes <out>.bin: u32 vertices, triangles, textured triangles (first in the list) and 0 |
u8 plain rgb and 0 | f32 min[3], step[3] | u16 positions, padded to 4 bytes | u16 indices,
and <out>.jpg, the texture, covering the mesh's x/y extent with +y at the top.

Run:  python -m src.recon.site_model 12 site/assets/data/coin_12
"""
from __future__ import annotations

import argparse
import struct

import cv2
import numpy as np
from scipy.interpolate import griddata

from src.recon.display_mesh import carve_object, iso_surface, scale_z_to_volume


def top_photo_texture(m, views, image, px):
    """The most vertical photo, resampled onto a px * px grid over the mesh's x/y extent."""
    i = int(np.argmin([v.R[2, 2] for v in views]))        # camera axis closest to straight down
    v = views[i]
    up = m.vertex_normals[:, 2] > 0.3
    lo, hi = m.bounds[:, :2]
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], px), np.linspace(hi[1], lo[1], px))
    gz = griddata(m.vertices[up, :2], m.vertices[up, 2], (gx, gy), method="nearest")
    p = (np.stack([gx, gy, gz], -1) @ v.R.T + np.ravel(v.t)) @ v.K.T
    u, w = (p[..., k] / p[..., 2] for k in (0, 1))
    return cv2.remap(image(i), u.astype(np.float32), w.astype(np.float32), cv2.INTER_CUBIC)[..., ::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("object")
    ap.add_argument("out")
    ap.add_argument("--faces", type=int, default=16000)
    ap.add_argument("--px", type=int, default=640)
    args = ap.parse_args()

    cap, _, hull, _ = carve_object(args.object, solid=True)
    smooth = iso_surface(hull, sigma=1.0, taubin=10)
    tex = top_photo_texture(smooth, cap.views, cap.image, args.px)
    m, z_scale = scale_z_to_volume(smooth, cap.v_true)
    small = m.simplify_quadric_decimation(face_count=args.faces)
    n = args.px // 4
    gold = np.median(tex[n:-n, n:-n], axis=(0, 1)).astype(np.uint8)       # middle of the top face
    top = small.face_normals[:, 2] > 0.6
    faces = np.r_[small.faces[top], small.faces[~top]].astype(np.uint16)
    lo, hi = small.bounds.astype(np.float32)
    step = (hi - lo) / 65535
    q = np.round((small.vertices - lo) / step).astype(np.uint16)
    centre = np.float32([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    with open(args.out + ".bin", "wb") as f:
        f.write(struct.pack("<IIII4B", len(q), len(faces), int(top.sum()), 0, *gold, 0))
        f.write(np.r_[lo - centre, step].astype(np.float32).tobytes())
        f.write(q.tobytes() + b"\0" * (-q.nbytes % 4))
        f.write(faces.tobytes())
    cv2.imwrite(args.out + ".jpg", tex[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{len(cap.views)} photos, {len(q)} vertices, {len(faces)} triangles ({top.sum()} textured), "
          f"volume {small.volume:.4f} cm3, height scaled x{z_scale:.2f}, size {np.round(10 * (hi - lo), 2)} mm")


if __name__ == "__main__":
    main()
