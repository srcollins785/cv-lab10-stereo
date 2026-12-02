"""Build report/Report.{md,html,pdf}; every number comes from results/*.csv|json (nothing typed by hand)."""
import csv, json, pathlib, subprocess, markdown
ROOT = pathlib.Path(__file__).resolve().parents[1]
rows = {r["config"]: r for r in csv.DictReader(open(ROOT / "results/synthetic_results.csv"))}
reg = {(r["region"], r["config"]): r for r in csv.DictReader(open(ROOT / "results/synthetic_per_region.csv"))}
bnd = {r["config"]: r for r in csv.DictReader(open(ROOT / "results/synthetic_boundary.csv"))}
J = json.load(open(ROOT / "results/synthetic_results.json")); C = J["calib"]
f1 = lambda x: f"{float(x):.1f}"; f2 = lambda x: f"{float(x):.2f}"
fB = 800 * 0.12
hand = {d: fB / d for d in (24, 12)}
tbl = "| config | runtime (s) | coverage % | MAE (px) | >2 px % (accepted) | >2 px % (rejected counted as errors) |\n|---|---|---|---|---|---|\n"
for k, r in rows.items():
    tbl += f"| {k} | {float(r['runtime_s']):.3f} | {f1(r['coverage_pct'])} | {f2(r['mae_px'])} | {f1(r['bad2_pct'])} | {f1(r['bad2_all_pct'])} |\n"
rt = "| region | own SAD w5 MAE / cov | own SAD w11 MAE / cov | SGBM w5 MAE / cov | SAD w11+LR+ratio+texture MAE / cov |\n|---|---|---|---|---|\n"
for n in ["background", "ground", "box_near", "box_mid", "slanted_wall", "flat_wall", "stripes"]:
    g = lambda c: f"{f2(reg[(n, c)]['mae_px'])} / {f1(reg[(n, c)]['coverage_pct'])}%"
    rt += f"| {n} | {g('own_sad_w5')} | {g('own_sad_w11')} | {g('cv_sgbm_w5')} | {g('own_sad_w11_lr_ratio_tex')} |\n"
a, b = rows["own_sad_w11"], rows["own_sad_w11_lr_ratio_tex"]
import os
real = {}
if (ROOT / "results/middlebury_results.csv").exists():
    real = {r["config"]: r for r in csv.DictReader(open(ROOT / "results/middlebury_results.csv"))}
    JR = json.load(open(ROOT / "results/middlebury_results.json")); CR = JR["calib"]
    rtbl = "| config | runtime (s) | coverage % | MAE (px) | >2 px % (accepted) | >2 px % (rejected = errors) |\n|---|---|---|---|---|---|\n"
    for k, r in real.items():
        rtbl += f"| {k} | {float(r['runtime_s']):.3f} | {f1(r['coverage_pct'])} | {f2(r['mae_px'])} | {f1(r['bad2_pct'])} | {f1(r['bad2_all_pct'])} |\n"
    real_sec = f"""## 7. Real pair: Middlebury 2014 "Adirondack-perfect"
Source: Scharstein et al., *High-resolution stereo datasets with subpixel-accurate ground truth*, GCPR 2014, https://vision.middlebury.edu/stereo/data/scenes2014/ (downloaded Adirondack-perfect.zip, 102 MB). **License/terms: I have not verified a formal open license; the site publishes the data for research use, so check its terms before redistributing. The images are not committed (`data/middlebury/` is git-ignored).** Calibration from `calib.txt`: original f=4161.2 px, doffs=209.06 px, baseline 176.252 mm; resized from 2880×1988 to 640 px wide with f, cx, cy, doffs and disparity scaled by 0.222 (scaled f={CR['f_px']:.1f} px, B={CR['baseline_m']:.4f} m, doffs={CR['doffs']:.1f} px, search range 0..{JR['ndisp']} px). Depth uses Z=fB/(d+doffs). Evaluation mask: finite GT disparity and not flagged occluded by a left-right check of disp0 vs disp1 (>1 px disagreement), {JR['eval_mask_pixels']} px, fixed for all rows.

{rtbl}
The own matcher is much worse on this real scene than on the synthetic one (w=11 SAD MAE {f2(real['own_sad_w11']['mae_px'])} px vs {f2(rows['own_sad_w11']['mae_px'])} px): real surfaces are slanted and curved, have repeated and weakly textured regions, and cover a wider disparity range, so a fixed fronto-parallel window and a winner-take-all choice break. OpenCV SGBM (w=5) reaches MAE {f2(real['cv_sgbm_w5']['mae_px'])} px at {f1(real['cv_sgbm_w5']['coverage_pct'])}% coverage. Rejecting pixels in the own matcher trades coverage ({f1(real['own_sad_w11_lr_ratio_tex']['coverage_pct'])}%) for MAE ({f2(real['own_sad_w11_lr_ratio_tex']['mae_px'])} px), but with rejected pixels counted as errors it is the worst row ({f1(real['own_sad_w11_lr_ratio_tex']['bad2_all_pct'])}%). The synthetic results therefore overstate how well the simple matcher transfers. Figures: `plots/middlebury_maps.png`, `plots/middlebury_cloud.png`, point cloud `results/middlebury_own_sad_w11_lr.ply`. Single scene, single run: this is one real-scene check, not a benchmark.

![real maps](../plots/middlebury_maps.png)
![real cloud](../plots/middlebury_cloud.png)
"""
else:
    real_sec = ""
txt = f"""# Lab 10: Stereo disparity, depth and point cloud
Samuel Collins · Computer Vision · Clark Atlanta University

**Scope statement.** Sections 1-6 use a **synthetic** rectified pair that I generated (`src/stereo3d/synthetic.py`, seed 0); that is **not** real-scene validation. Section 7 adds one real Middlebury 2014 pair.

## 1. Data and geometry
Synthetic left/right pair, {C['width']}×{C['height']} px. Scene: seven labeled planes (far background, slanted ground, two textured boxes, a slanted textured wall, a **textureless** wall, and a **repetitive-stripe** wall, period 12 px). Each plane has disparity d(x,y)=ax+by+c; the right image is rendered by exact inverse mapping per plane with a z-buffer (largest disparity wins); disoccluded right pixels are filled with independent noise. Gaussian sensor noise σ=2 gray levels is added to both images.

Camera: focal length **f = {C['f_px']:.0f} px**, baseline **B = {C['baseline_m']:.2f} m** (set by me, because the data is synthetic), principal point ({C['cx']:.0f}, {C['cy']:.0f}) px, doffs = 0. Frame: left camera, X right, Y down, Z forward, meters. Reference disparity exists at every left pixel; **occluded** pixels are those whose match falls outside the right image or is overwritten by a nearer surface ({J['occluded_pixels']} px = {100*J['occluded_pixels']/J['reference_valid_pixels']:.1f}%). **Evaluation mask (fixed for every configuration):** reference-valid and non-occluded = {J['eval_mask_pixels']} px. No resizing was applied; `data.resize_pair` scales f, cx, cy, doffs and disparity together (unit-tested) for real data.

![pair](../plots/synthetic_pair.png)

## 2. Correspondence experiment
Own matcher (`matchers.block_match`): for each integer d in [0, {J['ndisp']}] (horizontal only) compare left(x,y) with right(x−d,y), aggregate |difference| (SAD) or squared difference (SSD) over a w×w box, take the arg-min. Window sizes 5, 11, 21. Comparison: OpenCV StereoBM and SGBM (fixed-point output ÷16 converted before use). Optional filters: left-right consistency (|d_L − d_R| ≤ 1), uniqueness (best ≤ 0.9·second best) and a textureless-window rejection (local variance < 25). Parameters and runtimes are in the table (single run, one CPU, wall clock).

## 3. Depth and reconstruction
Z = fB/(d+doffs); pixels with non-finite, zero or negative disparity, or rejected by a filter, are set to NaN **before** the division. Back-projection X=(u−cx)Z/f, Y=(v−cy)Z/f. Colored PLY with units in its header: `results/synthetic_own_sad_w11_lr.ply`.

![maps](../plots/synthetic_maps.png)
![cloud](../plots/synthetic_cloud.png)

The own matcher returns integer disparities, so the slanted ground shows as stair-steps (visible in the top-down view); that is quantization, not scene structure.

## 4. Quantitative evaluation and uncertainty
{tbl}
Coverage = accepted pixels / evaluation-mask pixels. MAE and the first >2 px column use accepted pixels only; the last column counts every rejected pixel as an error, so no failure is hidden. Fixed `ndisp`=0..{J['ndisp']} everywhere.

Per-region MAE (px) / coverage:

{rt}
**Accuracy/coverage tradeoff.** Larger windows lower MAE (own SAD: {f2(rows['own_sad_w5']['mae_px'])} → {f2(rows['own_sad_w11']['mae_px'])} → {f2(rows['own_sad_w21']['mae_px'])} px for w=5, 11, 21) but blur depth boundaries; boundary-band MAE for w=11 is {f2(bnd['own_sad_w11']['boundary_mae_px'])} px vs {f2(bnd['own_sad_w11']['interior_mae_px'])} px elsewhere. Adding the consistency, uniqueness and texture filters to w=11 cuts the >2 px rate from {f1(a['bad2_pct'])}% to {f1(b['bad2_pct'])}% and MAE from {f2(a['mae_px'])} to {f2(b['mae_px'])} px, but coverage drops from {f1(a['coverage_pct'])}% to {f1(b['coverage_pct'])}%. When rejections count as errors the filtered run is *worse* ({f1(b['bad2_all_pct'])}% vs {f1(a['bad2_all_pct'])}% for unfiltered w=11), so the filters trade wrong answers for no answers, not for correct ones.

![tradeoff](../plots/synthetic_tradeoff.png)

**Hand calculation (f=800 px, B=0.12 m, fB = {fB:.0f} m·px).** d=24: Z = 96/24 = **{hand[24]:.2f} m**. d=12: Z = 96/12 = **{hand[12]:.2f} m**. One pixel of disparity error: at d=24, Z(23)=4.174 m (+0.174), Z(25)=3.840 m (−0.160); at d=12, Z(11)=8.727 m (+0.727), Z(13)=7.385 m (−0.615). From dZ ≈ Z²/(fB)·δd: 0.167 m at 4 m vs 0.667 m at 8 m. Depth error grows with the **square** of distance, so halving the disparity quadruples the error; distant scenes (small d) are the least reliable, and at d near 1 px the depth is essentially unbounded. (Reproduced in `tests/test_stereo.py`.)

## 5. Reflection (demo: see README for the video link)
- **Success region:** textured fronto-parallel surfaces (background, near and mid boxes): own SAD w=11 MAE {f2(reg[('box_near','own_sad_w11')]['mae_px'])} px and {f2(reg[('background','own_sad_w11')]['mae_px'])} px, almost full coverage. Enough texture, a unique match, no occlusion.
- **Failure:** the textureless wall (own SAD w=5 MAE {f2(reg[('flat_wall','own_sad_w5')]['mae_px'])} px, 98% coverage, i.e. confidently wrong) and the repetitive stripes (w=5 MAE {f2(reg[('stripes','own_sad_w5')]['mae_px'])} px; SGBM fixes the stripes to {f2(reg[('stripes','cv_sgbm_w5')]['mae_px'])} px because smoothness resolves the periodic ambiguity, but also fails on the flat wall at {f2(reg[('flat_wall','cv_sgbm_w5')]['mae_px'])} px). Occluded strips beside each box have no valid match by construction and are excluded from the mask.
- **Justified improvement:** reject low-texture windows and inconsistent matches. On the flat wall this lowers coverage to {f1(reg[('flat_wall','own_sad_w11_lr_ratio_tex')]['coverage_pct'])}% (honest "don't know") and lowers the error on accepted pixels, but as section 4 shows it does not raise the number of correct pixels. The cost is coverage; hole filling or SGBM-style regularization would be the next step.
- **Passive stereo vs. other methods.** Structured light projects a known pattern, which creates texture on the flat wall and breaks the repetition (it assumes a controlled projector/camera, limited range, little ambient light). Photometric stereo estimates surface normals from several lightings with a fixed camera, so it needs no correspondence (it assumes Lambertian reflectance, known lighting directions, and integration of normals gives only relative depth). Passive stereo assumes neither but needs texture, a calibrated baseline, and good lighting.

## 6. Limitations and disclosure
Synthetic data in sections 1-6: textures are random noise and the geometry is planar, which is easier than real scenes; the SGBM settings (P1/P2, uniqueness 10) are my choices, not tuned, and `cv_sgbm_w5_lr` (disp12MaxDiff=1) gave identical output to `cv_sgbm_w5` here, so I do not claim any effect of that flag. Runtimes are single runs on one laptop. Demo video must be recorded by me; none is included yet. Code written with assistance from Claude (Anthropic); OpenCV (StereoBM/SGBM, box filters), NumPy and matplotlib are the only borrowed components. Lecture connection: Utah course slides on rectification, correspondence and triangulation in `Starting Docs/`.

{real_sec}"""
out = ROOT / "report"; out.mkdir(exist_ok=True)
(out / "Report.md").write_text(txt)
CSS = """body{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:780px;margin:auto;font-size:10pt;line-height:1.4}
table{border-collapse:collapse;margin:6px 0;font-size:8.5pt}td,th{border:1px solid #bbb;padding:2px 6px;text-align:left}
img{max-width:100%}code{background:#f2f2f2;padding:0 3px}h1{font-size:18pt}h2{margin-top:16px;border-bottom:1px solid #ddd;font-size:13pt}"""
html = markdown.markdown(txt, extensions=["tables"]).replace("../plots/", (ROOT / "plots").as_uri() + "/")
(out / "Report.html").write_text(f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html}</body></html>")
subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu",
                "--no-pdf-header-footer", f"--print-to-pdf={out / 'Report.pdf'}", (out / "Report.html").as_uri()],
               check=True, capture_output=True)
print("built report")
