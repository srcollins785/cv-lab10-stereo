"""Depth from disparity, back-projection, PLY export.

Convention: left-camera frame, X right, Y down, Z forward (meters).
Rectified pair: Z = f*B / (d + doffs); doffs = cx_right - cx_left (0 for synthetic).
"""
import numpy as np


def depth_from_disparity(d, f, B, doffs=0.0, valid=None):
    """Z in meters. Pixels that are invalid, non-finite or have d+doffs <= 0 become NaN
    *before* any division."""
    d = np.asarray(d, np.float64)
    ok = np.isfinite(d) & ((d + doffs) > 0)
    if valid is not None:
        ok &= valid
    Z = np.full(d.shape, np.nan)
    Z[ok] = f * B / (d[ok] + doffs)
    return Z


def backproject(Z, f, cx, cy):
    """Return (N,3) XYZ (m) and (N,2) pixel coords for finite-Z pixels."""
    v, u = np.nonzero(np.isfinite(Z))
    z = Z[v, u]
    return np.stack([(u - cx) * z / f, (v - cy) * z / f, z], 1), np.stack([u, v], 1)


def write_ply(path, xyz, rgb):
    rgb = np.asarray(rgb, np.uint8)
    with open(path, "w") as fh:
        fh.write("ply\nformat ascii 1.0\n")
        fh.write("comment units: meters; frame: left camera; X right, Y down, Z forward\n")
        fh.write(f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n")
        fh.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(xyz, rgb):
            fh.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")


def depth_error_per_pixel(d, f, B, delta=1.0, doffs=0.0):
    """Z(d-delta) and Z(d+delta) deviations from Z(d): one-pixel uncertainty."""
    z0 = f * B / (d + doffs)
    return f * B / (d - delta + doffs) - z0, f * B / (d + delta + doffs) - z0
