"""Dataset loading. Resizing scales f, cx, cy, doffs, disparities and reference data consistently."""
import json, re
import numpy as np
import cv2


def scale_calib(calib, s):
    c = dict(calib)
    for k in ("f_px", "cx", "cy", "doffs"):
        c[k] = calib[k] * s            # baseline (m) is unchanged by resizing
    c["width"] = int(round(calib["width"] * s)); c["height"] = int(round(calib["height"] * s))
    return c


def resize_pair(left, right, disp, calib, mask=None, width=640):
    """Resize images (area), disparity (nearest, values * s), mask (nearest); return scaled calib."""
    s = width / left.shape[1]
    h = int(round(left.shape[0] * s))
    r = lambda im, interp: cv2.resize(im, (width, h), interpolation=interp)
    d = r(disp.astype(np.float32), cv2.INTER_NEAREST) * s
    m = None if mask is None else r(mask.astype(np.uint8), cv2.INTER_NEAREST).astype(bool)
    c = scale_calib(calib, s); c["width"], c["height"] = width, h
    return r(left, cv2.INTER_AREA), r(right, cv2.INTER_AREA), d, m, c


def read_pfm(path):
    with open(path, "rb") as fh:
        hdr = fh.readline().strip(); assert hdr in (b"Pf", b"PF")
        w, h = map(int, re.findall(rb"\d+", fh.readline()))
        sc = float(fh.readline()); dt = "<f4" if sc < 0 else ">f4"
        a = np.frombuffer(fh.read(), dt).reshape(h, w)
    return np.flipud(a).astype(np.float32)


def parse_middlebury_calib(path):
    kv = {}
    for line in open(path):
        if "=" in line:
            k, v = line.strip().split("=", 1); kv[k] = v
    cam0 = np.array(re.findall(r"[-\d.e+]+", kv["cam0"]), float).reshape(3, 3)
    return dict(f_px=cam0[0, 0], cx=cam0[0, 2], cy=cam0[1, 2], doffs=float(kv["doffs"]),
                baseline_m=float(kv["baseline"]) / 1000.0, width=int(kv["width"]),
                height=int(kv["height"]), ndisp=int(kv["ndisp"]))


def load_middlebury(folder, width=640):
    """Folder holds im0.png, im1.png, calib.txt, disp0.pfm (Middlebury 2014). Returns the scene dict.
    Reference-valid = finite GT disparity. Occlusion map: left-right check on GT (disp0 vs disp1 if present)."""
    from pathlib import Path
    p = Path(folder)
    L = cv2.imread(str(p / "im0.png")); R = cv2.imread(str(p / "im1.png"))
    D = read_pfm(p / "disp0.pfm"); calib = parse_middlebury_calib(p / "calib.txt")
    valid = np.isfinite(D) & (D > 0)
    D = np.where(valid, D, 0)
    l, r, d, v, c = resize_pair(L, R, D, calib, valid, width)
    occ = np.zeros_like(v)
    if (p / "disp1.pfm").exists():
        D1 = read_pfm(p / "disp1.pfm"); D1 = np.where(np.isfinite(D1), D1, 0)
        _, _, d1, _, _ = resize_pair(L, R, D1, calib, None, width)
        H, W = d.shape; xs = np.arange(W)[None].repeat(H, 0)
        xr = np.clip(np.rint(xs - d).astype(int), 0, W - 1)
        occ = np.abs(np.take_along_axis(d1, xr, 1) - d) > 1.0
    c["ndisp_scaled"] = int(np.ceil(c["ndisp"] * width / calib["width"] / 16.0) * 16)
    return dict(left=cv2.cvtColor(l, cv2.COLOR_BGR2RGB), right=cv2.cvtColor(r, cv2.COLOR_BGR2RGB),
                disp=d, occ=occ, valid=v, calib=c, dmax=c["ndisp_scaled"])
