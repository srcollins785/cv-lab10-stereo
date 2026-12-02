"""Run all matcher configs on a fixed pair and fixed masks; save CSV/JSON/npz. Usage: run_experiment.py [synthetic|middlebury PATH]"""
import sys, json, csv, pathlib
import numpy as np, cv2
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from stereo3d import matchers as M
from stereo3d.evaluate import evaluate
from stereo3d.synthetic import make_scene
from stereo3d.data import load_middlebury

kind = sys.argv[1] if len(sys.argv) > 1 else "synthetic"
if kind == "synthetic":
    S = make_scene(seed=0); tag = "synthetic"; ndisp = 48
else:
    S = load_middlebury(sys.argv[2]); tag = "middlebury"; ndisp = S["dmax"]
gl = cv2.cvtColor(S["left"], cv2.COLOR_BGR2GRAY) if S["left"].ndim == 3 and kind == "synthetic" else (
    cv2.cvtColor(S["left"], cv2.COLOR_RGB2GRAY) if S["left"].ndim == 3 else S["left"])
gr = cv2.cvtColor(S["right"], cv2.COLOR_RGB2GRAY) if S["right"].ndim == 3 else S["right"]
gt, valid, occ = S["disp"], S["valid"], S["occ"]
mask = valid & ~occ                      # evaluation mask: reference-valid AND non-occluded (fixed for all configs)
mask_all = valid                         # secondary: reference-valid incl. occluded

configs = []
for w in (5, 11, 21):
    configs.append((f"own_sad_w{w}", lambda w=w: M.run_own(gl, gr, ndisp, w, "sad")))
for w in (5, 11):
    configs.append((f"own_ssd_w{w}", lambda w=w: M.run_own(gl, gr, ndisp, w, "ssd")))
configs.append(("own_sad_w11_lr", lambda: M.run_own(gl, gr, ndisp, 11, "sad", lr=True)))
configs.append(("own_sad_w11_lr_ratio_tex", lambda: M.run_own(gl, gr, ndisp, 11, "sad", lr=True, ratio=0.9, min_tex=25.0)))
for w in (5, 11):
    configs.append((f"cv_bm_w{w}", lambda w=w: M.run_bm(gl, gr, ndisp, w)))
for w in (5, 11):
    configs.append((f"cv_sgbm_w{w}", lambda w=w: M.run_sgbm(gl, gr, ndisp, w)))
configs.append(("cv_sgbm_w5_lr", lambda: M.run_sgbm(gl, gr, ndisp, 5, lr=True)))

rows, disps = [], {}
for name, fn in configs:
    d, t = fn()
    d = np.where(d > 0, d, np.nan).astype(np.float32)       # zero disparity is not a valid match
    disps[name] = d
    e = evaluate(d, gt, mask); e2 = evaluate(d, gt, mask_all)
    rows.append(dict(config=name, runtime_s=round(t, 3), **e,
                     mae_incl_occ_px=e2["mae_px"], coverage_incl_occ_pct=e2["coverage_pct"],
                     params=f"ndisp=0..{ndisp}"))
    print(f"{name:28s} t={t:6.2f}s cov={e['coverage_pct']:5.1f}% MAE={e['mae_px']:.3f} bad2={e['bad2_pct']:.1f}% bad2_all={e['bad2_all_pct']:.1f}%")

res = ROOT / "results"; res.mkdir(exist_ok=True)
with open(res / f"{tag}_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
np.savez_compressed(res / f"{tag}_disparities.npz", **disps)
json.dump(dict(calib=S["calib"], eval_mask_pixels=int(mask.sum()), reference_valid_pixels=int(valid.sum()),
               occluded_pixels=int((valid & occ).sum()), ndisp=ndisp, rows=rows), open(res / f"{tag}_results.json", "w"), indent=1)

if tag == "synthetic":                     # per-region breakdown on the same mask
    reg = []
    for k, n in enumerate(S["names"]):
        m = mask & (S["label"] == k)
        for name in disps:
            e = evaluate(disps[name], gt, m); reg.append(dict(region=n, config=name, **e))
    with open(res / "synthetic_per_region.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, reg[0].keys()); w.writeheader(); w.writerows(reg)
    # error from occluded pixels, boundary band: pixels within 3 px of a label edge
    lab = S["label"].astype(np.uint8)
    edge = cv2.dilate((cv2.Canny(lab * 30, 10, 20) > 0).astype(np.uint8), np.ones((7, 7))).astype(bool)
    b = []
    for name in disps:
        b.append(dict(config=name, **{f"boundary_{k}": v for k, v in evaluate(disps[name], gt, mask & edge).items()},
                      **{f"interior_{k}": v for k, v in evaluate(disps[name], gt, mask & ~edge).items()}))
    with open(res / "synthetic_boundary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, b[0].keys()); w.writeheader(); w.writerows(b)
