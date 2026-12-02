import numpy as np, cv2, pytest
from stereo3d.geometry import depth_from_disparity, backproject, write_ply, depth_error_per_pixel
from stereo3d.matchers import block_match, run_own
from stereo3d.data import scale_calib, resize_pair
from stereo3d.evaluate import evaluate

# --- hand calculation (done first): f=800, B=0.12 -> fB = 96 m*px
def test_hand_calc_depth():
    assert depth_from_disparity(np.array([24.0]), 800, 0.12)[0] == pytest.approx(4.0)
    assert depth_from_disparity(np.array([12.0]), 800, 0.12)[0] == pytest.approx(8.0)

def test_one_pixel_uncertainty():
    lo, hi = depth_error_per_pixel(24.0, 800, 0.12)
    assert lo == pytest.approx(96 / 23 - 4); assert hi == pytest.approx(96 / 25 - 4)
    lo, hi = depth_error_per_pixel(12.0, 800, 0.12)
    assert lo == pytest.approx(96 / 11 - 8, abs=1e-9) and hi == pytest.approx(96 / 13 - 8)
    assert abs(lo) > 4 * abs(depth_error_per_pixel(24.0, 800, 0.12)[0]) * 0.9   # farther -> larger error

def test_invalid_masked_before_division():
    d = np.array([0.0, -1.0, np.nan, 10.0])
    with np.errstate(all="raise"):
        Z = depth_from_disparity(d, 800, 0.12)
    assert np.isnan(Z[:3]).all() and Z[3] == pytest.approx(9.6)

def test_doffs():
    assert depth_from_disparity(np.array([10.0]), 800, 0.12, doffs=2.0)[0] == pytest.approx(8.0)

def test_backproject_principal_point():
    Z = np.full((5, 5), 2.0)
    xyz, uv = backproject(Z, 100.0, 2.0, 2.0)
    c = xyz[(uv[:, 0] == 2) & (uv[:, 1] == 2)][0]
    assert np.allclose(c, [0, 0, 2.0])
    r = xyz[(uv[:, 0] == 4) & (uv[:, 1] == 2)][0]
    assert r[0] == pytest.approx(2 * 2.0 / 100.0)

def test_ply_header_count(tmp_path):
    xyz = np.random.rand(7, 3); write_ply(tmp_path / "a.ply", xyz, np.zeros((7, 3)))
    txt = (tmp_path / "a.ply").read_text()
    assert "element vertex 7" in txt and txt.count("\n") == 7 + 11

def test_matcher_recovers_known_shift():
    rng = np.random.default_rng(1)
    L = cv2.GaussianBlur(rng.normal(128, 40, (60, 120)).astype(np.float32), (0, 0), 1)
    R = np.roll(L, -9, axis=1)               # right[x] = left[x+9]  -> d = 9
    for cost in ("sad", "ssd"):
        d = block_match(L, R, 20, 7, cost)
        assert np.median(d[10:-10, 30:-30]) == 9

def test_search_range_is_respected():
    rng = np.random.default_rng(2)
    L = rng.normal(128, 40, (40, 100)).astype(np.float32); R = np.roll(L, -15, 1)
    d = block_match(L, R, 10, 5)
    assert np.nanmax(d) <= 10

def test_resize_scales_everything_consistently():
    c = dict(f_px=1000.0, cx=500.0, cy=300.0, doffs=3.0, baseline_m=0.1, width=1000, height=600)
    im = np.zeros((600, 1000), np.uint8); D = np.full((600, 1000), 40, np.float32)
    l, r, d, m, c2 = resize_pair(im, im, D, c, None, 500)
    assert c2["f_px"] == 500 and c2["cx"] == 250 and c2["doffs"] == 1.5 and c2["baseline_m"] == 0.1
    assert d[0, 0] == 20
    # metric depth must not change with resizing
    assert 1000 * 0.1 / (40 + 3) == pytest.approx(c2["f_px"] * 0.1 / (d[0, 0] + c2["doffs"]))

def test_evaluate_counts_rejections():
    gt = np.full((4, 4), 10.0); pred = gt.copy(); pred[0, :] = np.nan; pred[1, 0] = 14
    m = np.ones((4, 4), bool); e = evaluate(pred, gt, m)
    assert e["coverage_pct"] == 75.0 and e["mae_px"] == pytest.approx(4 / 12)
    assert e["bad2_all_pct"] == pytest.approx(100 * (1 + 4) / 16)
