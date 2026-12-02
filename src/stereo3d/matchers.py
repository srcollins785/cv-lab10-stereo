"""Block matchers. Own SAD/SSD (horizontal search only) and OpenCV wrappers."""
import time
import numpy as np
import cv2


def block_match(left, right, dmax, win, cost="sad", dmin=0, return_cost=False):
    """Own matcher on grayscale float images. Left is reference; candidate x_r = x_l - d, d in [dmin, dmax].
    Aggregation is a box filter over win x win. Returns disparity (float32, NaN where no candidate fits)
    and optionally best/second-best costs for confidence tests."""
    L = left.astype(np.float32); R = right.astype(np.float32)
    H, W = L.shape
    best = np.full((H, W), np.inf, np.float32); second = best.copy()
    disp = np.full((H, W), np.nan, np.float32)
    for d in range(dmin, dmax + 1):
        sh = np.full_like(R, np.nan)
        if d == 0:
            sh = R.copy()
        else:
            sh[:, d:] = R[:, :-d]          # sh[x] = R[x-d]
        diff = np.abs(L - sh) if cost == "sad" else (L - sh) ** 2
        c = cv2.boxFilter(np.nan_to_num(diff, nan=1e6), -1, (win, win), normalize=True,
                          borderType=cv2.BORDER_REPLICATE)
        c[:, :d] = np.inf                  # candidate lies outside the right image
        better = c < best
        second = np.where(better, best, np.minimum(second, c))
        best = np.where(better, c, best); disp[better] = d
    disp[~np.isfinite(best)] = np.nan
    return (disp, best, second) if return_cost else disp


def lr_check(dl, dr, tol=1.0):
    """Left-right consistency: valid where |dl(x) - dr(x - dl)| <= tol."""
    H, W = dl.shape
    xs = np.arange(W)[None, :].repeat(H, 0)
    xr = np.clip(np.rint(xs - np.nan_to_num(dl, nan=0)).astype(int), 0, W - 1)
    dr_at = np.take_along_axis(dr, xr, 1)
    return np.isfinite(dl) & np.isfinite(dr_at) & (np.abs(dl - dr_at) <= tol)


def block_match_right(left, right, dmax, win, cost="sad"):
    """Right-reference disparity by mirroring: flip both images and swap roles."""
    return block_match(right[:, ::-1], left[:, ::-1], dmax, win, cost)[:, ::-1]


def run_own(left, right, dmax, win, cost="sad", lr=False, ratio=None, min_tex=None):
    """Own matcher with optional confidence filters. Returns disp (NaN = rejected), info dict."""
    t = time.perf_counter()
    d, b, s = block_match(left, right, dmax, win, cost, return_cost=True)
    if lr:
        dr = block_match_right(left, right, dmax, win, cost)
        d = np.where(lr_check(d, dr), d, np.nan)
    if ratio is not None:                      # uniqueness: best must beat second by margin
        d = np.where(b <= ratio * s, d, np.nan)
    if min_tex is not None:                    # reject textureless windows
        g = left.astype(np.float32)
        var = cv2.boxFilter(g * g, -1, (win, win)) - cv2.boxFilter(g, -1, (win, win)) ** 2
        d = np.where(var >= min_tex, d, np.nan)
    return d.astype(np.float32), time.perf_counter() - t


def run_bm(left, right, ndisp, win):
    """OpenCV StereoBM (fixed-point output /16 converted here)."""
    t = time.perf_counter()
    m = cv2.StereoBM_create(numDisparities=ndisp, blockSize=win)
    d = m.compute(left, right).astype(np.float32) / 16.0
    d[d < 0] = np.nan
    return d, time.perf_counter() - t


def run_sgbm(left, right, ndisp, win, lr=False):
    """OpenCV SGBM (fixed-point output /16 converted here)."""
    t = time.perf_counter()
    m = cv2.StereoSGBM_create(minDisparity=0, numDisparities=ndisp, blockSize=win,
                              P1=8 * win * win, P2=32 * win * win, uniquenessRatio=10,
                              disp12MaxDiff=1 if lr else -1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = m.compute(left, right).astype(np.float32) / 16.0
    d[d < 0] = np.nan
    return d, time.perf_counter() - t
