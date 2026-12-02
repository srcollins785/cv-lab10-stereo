"""Figures, depth maps, PLY from saved disparities. Usage: make_plots.py [synthetic|middlebury PATH] [config]"""
import sys, json, pathlib
import numpy as np, cv2, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from stereo3d.synthetic import make_scene
from stereo3d.data import load_middlebury
from stereo3d.geometry import depth_from_disparity, backproject, write_ply, depth_error_per_pixel
import csv

kind = sys.argv[1] if len(sys.argv) > 1 else "synthetic"
S = make_scene(seed=0) if kind == "synthetic" else load_middlebury(sys.argv[2])
tag = "synthetic" if kind == "synthetic" else "middlebury"
cfg = sys.argv[-1] if sys.argv[-1].startswith(("own", "cv")) else "own_sad_w11_lr"
D = np.load(ROOT / "results" / f"{tag}_disparities.npz")
c = S["calib"]; f, B, cx, cy, doffs = c["f_px"], c["baseline_m"], c["cx"], c["cy"], c["doffs"]
pl = ROOT / "plots"; pl.mkdir(exist_ok=True)
rgb = S["left"] if S["left"].ndim == 3 and kind != "synthetic" else cv2.cvtColor(S["left"], cv2.COLOR_GRAY2RGB)
rgbR = S["right"] if S["right"].ndim == 3 else cv2.cvtColor(S["right"], cv2.COLOR_GRAY2RGB)
d = D[cfg]; gt = S["disp"]; mask = S["valid"] & ~S["occ"]
vmax = float(np.nanpercentile(gt[S["valid"]], 99))

# 1. input pair
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4)); ax[0].imshow(rgb); ax[0].set_title("left"); ax[1].imshow(rgbR); ax[1].set_title("right")
[a.axis("off") for a in ax]; fig.tight_layout(); fig.savefig(pl / f"{tag}_pair.png", dpi=130); plt.close(fig)

# 2. disparity (pred + GT + error) with scale, depth with units, invalid mask
Z = depth_from_disparity(d, f, B, doffs)                    # NaN already masks invalid/zero disparity
Zgt = depth_from_disparity(np.where(S["valid"], gt, np.nan), f, B, doffs)
invalid = ~np.isfinite(d)
fig, ax = plt.subplots(2, 3, figsize=(12, 6.6))
im = ax[0, 0].imshow(d, cmap="turbo", vmin=0, vmax=vmax); ax[0, 0].set_title(f"disparity: {cfg}"); plt.colorbar(im, ax=ax[0, 0], label="px")
im = ax[0, 1].imshow(np.where(S["valid"], gt, np.nan), cmap="turbo", vmin=0, vmax=vmax); ax[0, 1].set_title("ground-truth disparity"); plt.colorbar(im, ax=ax[0, 1], label="px")
err = np.where(mask & np.isfinite(d), np.abs(d - gt), np.nan)
im = ax[0, 2].imshow(err, cmap="magma", vmin=0, vmax=4); ax[0, 2].set_title("|error| on eval mask"); plt.colorbar(im, ax=ax[0, 2], label="px (clipped at 4)")
zmax = float(np.nanpercentile(Zgt, 99))
im = ax[1, 0].imshow(Z, cmap="viridis_r", vmin=0, vmax=zmax); ax[1, 0].set_title("depth Z = fB/(d+doffs)"); plt.colorbar(im, ax=ax[1, 0], label="Z (m)")
ax[1, 1].imshow(invalid, cmap="gray_r"); ax[1, 1].set_title(f"invalid/rejected mask ({100*invalid.mean():.1f}% of image)")
ax[1, 2].imshow(np.where(S["valid"], S["occ"], np.nan), cmap="gray_r"); ax[1, 2].set_title("GT occlusion mask (excluded from eval)")
[a.axis("off") for a in ax.ravel()]; fig.tight_layout(); fig.savefig(pl / f"{tag}_maps.png", dpi=120); plt.close(fig)

# 3. PLY + two views
xyz, uv = backproject(Z, f, cx, cy)
col = rgb[uv[:, 1], uv[:, 0]]
(ROOT / "results").mkdir(exist_ok=True)
write_ply(ROOT / "results" / f"{tag}_{cfg}.ply", xyz, col)
sel = np.random.default_rng(0).choice(len(xyz), min(len(xyz), 40000), replace=False)
lim = [np.percentile(xyz[:, i], [1, 99]) for i in range(3)]          # trim far outliers for display only
fig = plt.figure(figsize=(11, 4.8))
for i, (el, az, ttl) in enumerate([(15, -72, "view 1: oblique from front-left"), (80, -90, "view 2: top-down (depth layering)")]):
    a = fig.add_subplot(1, 2, i + 1, projection="3d")
    a.scatter(xyz[sel, 0], xyz[sel, 2], -xyz[sel, 1], c=col[sel] / 255.0, s=0.8)
    a.set_xlabel("X right (m)"); a.set_ylabel("Z forward (m)"); a.set_zlabel("-Y up (m)"); a.set_title(ttl)
    a.set_xlim(lim[0]); a.set_ylim(lim[2]); a.set_zlim(-lim[1][1], -lim[1][0])
    a.set_box_aspect((1, 1, 0.6)); a.view_init(elev=el, azim=az)
fig.tight_layout(); fig.savefig(pl / f"{tag}_cloud.png", dpi=130); plt.close(fig)

# 4. accuracy/coverage tradeoff + depth error vs disparity (synthetic or real alike)
rows = list(csv.DictReader(open(ROOT / "results" / f"{tag}_results.csv")))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for r in rows:
    own = r["config"].startswith("own")
    ax[0].scatter(float(r["coverage_pct"]), float(r["mae_px"]), c="C0" if own else "C1", s=36)
    ax[0].annotate(r["config"].replace("own_", "").replace("cv_", "cv "), (float(r["coverage_pct"]), float(r["mae_px"])), fontsize=6.5)
ax[0].set_xlabel("coverage of reference-valid, non-occluded pixels (%)"); ax[0].set_ylabel("disparity MAE on accepted (px)")
ax[0].set_title("accuracy vs coverage (blue = own matcher, orange = OpenCV)")
ds = np.linspace(4, 60, 200); lo, hi = depth_error_per_pixel(ds, 800, 0.12)
ax[1].plot(ds, hi * -1, label="Z(d-1)-Z(d)"); ax[1].plot(ds, lo, label="Z(d+1) vs Z(d) magnitude", alpha=0)
ax[1].plot(ds, np.abs(depth_error_per_pixel(ds, 800, 0.12, +1)[0]), "--", label="|Z(d+1)-Z(d)|")
ax[1].set_xlabel("disparity d (px)"); ax[1].set_ylabel("depth error for 1 px (m)"); ax[1].set_title("f=800, B=0.12: error grows as d shrinks (Z grows)")
ax[1].legend(); fig.tight_layout(); fig.savefig(pl / f"{tag}_tradeoff.png", dpi=130); plt.close(fig)
print("PLY points:", len(xyz), " wrote plots for", tag, cfg)
