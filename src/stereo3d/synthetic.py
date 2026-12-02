"""Synthetic rectified stereo pair with exact ground truth.

Scene = labeled planes in the LEFT image, each with disparity d(x,y)=a*x+b*y+c and its own texture.
The RIGHT image is rendered by exact inverse mapping per plane (x_left = (x_r + b*y + c)/(1-a)) with a
z-buffer (largest disparity wins), so ground truth is exact up to bilinear texture sampling.
Disoccluded right pixels get independent noise (nothing is copied from the left image).
"""
import numpy as np
import cv2

CALIB = dict(f_px=700.0, baseline_m=0.12, cx=320.0, cy=200.0, doffs=0.0, width=640, height=400)


def _tex(rng, H, W, kind):
    if kind == "noise":
        t = rng.normal(0, 1, (H + 40, W + 120)).astype(np.float32)
        t = cv2.GaussianBlur(t, (0, 0), 1.2)
        return np.clip(128 + 60 * t / t.std(), 0, 255)
    if kind == "flat":                                  # textureless: constant + faint noise
        return np.clip(150 + rng.normal(0, 0.8, (H + 40, W + 120)), 0, 255).astype(np.float32)
    if kind == "stripes":                               # repetitive: vertical stripes, period 12 px
        x = np.arange(W + 120, dtype=np.float32)[None, :].repeat(H + 40, 0)
        return (128 + 90 * np.sign(np.sin(2 * np.pi * x / 12.0))).astype(np.float32)
    raise ValueError(kind)


def _sample(tex, x, y):
    return cv2.remap(tex, (x + 60).astype(np.float32), (y + 20).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def make_scene(seed=0, calib=CALIB):
    rng = np.random.default_rng(seed)
    W, H = calib["width"], calib["height"]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    label = np.zeros((H, W), np.int32)
    # plane list: (name, a, b, c, texture kind); label 0 = far background
    planes = [("background", 0, 0, 8.0, "noise"),
              ("ground", 0, 0.07, -10.0, "noise"),           # slanted ground: d grows toward bottom
              ("box_near", 0, 0, 34.0, "noise"),
              ("box_mid", 0, 0, 22.0, "noise"),
              ("flat_wall", 0, 0, 26.0, "flat"),            # textureless patch
              ("stripes", 0, 0, 16.0, "stripes"),           # repetitive patch
              ("slanted_wall", 0.04, 0, 12.0, "noise")]     # d varies with x
    label[(yy > 250)] = 1
    label[(slice(80, 230), slice(60, 190))] = 2
    label[(slice(150, 300), slice(240, 330))] = 3
    label[(slice(60, 150), slice(380, 470))] = 4
    label[(slice(200, 330), slice(400, 520))] = 5
    label[(slice(40, 140), slice(520, 620))] = 6
    D = np.zeros((H, W), np.float32)
    texL = np.zeros((H, W), np.float32)
    texs = [_tex(rng, H, W, p[4]) for p in planes]
    for k, (_, a, b, c, _) in enumerate(planes):
        m = label == k
        D[m] = a * xx[m] + b * yy[m] + c
        texL[m] = _sample(texs[k], xx, yy)[m]
    # right image
    best = np.full((H, W), -np.inf, np.float32); texR = np.zeros((H, W), np.float32)
    dR = np.full((H, W), np.nan, np.float32)
    for k, (_, a, b, c, _) in enumerate(planes):
        xs = (xx + b * yy + c) / (1 - a)
        xi = np.clip(np.rint(xs).astype(int), 0, W - 1)
        ok = (xs >= 0) & (xs <= W - 1) & (label[yy.astype(int), xi] == k)
        d = a * xs + b * yy + c
        take = ok & (d > best)
        best[take] = d[take]; dR[take] = d[take]
        texR[take] = _sample(texs[k], xs, yy)[take]
    holes = ~np.isfinite(dR)
    texR[holes] = rng.uniform(40, 215, holes.sum())
    noise = lambda im: np.clip(im + rng.normal(0, 2.0, im.shape), 0, 255).astype(np.uint8)
    left, right = noise(texL), noise(texR)
    # left occlusion: target in right image outside view, or a nearer surface won there
    xr = np.rint(xx - D).astype(int)
    inb = xr >= 0
    dwin = dR[yy.astype(int), np.clip(xr, 0, W - 1)]
    occ = ~inb | ~(np.abs(dwin - D) < 1.0)
    valid = np.ones((H, W), bool)                 # GT exists everywhere in left view
    return dict(left=left, right=right, disp=D, occ=occ, valid=valid, label=label,
                names=[p[0] for p in planes], calib=dict(calib), dmax=64)
