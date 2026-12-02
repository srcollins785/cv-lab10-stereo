# Lab 10: Stereo disparity, depth and point cloud
Samuel Collins · Computer Vision · Clark Atlanta University

**Scope statement.** Sections 1-6 use a **synthetic** rectified pair that I generated (`src/stereo3d/synthetic.py`, seed 0); that is **not** real-scene validation. Section 7 adds one real Middlebury 2014 pair.

## 1. Data and geometry
Synthetic left/right pair, 640×400 px. Scene: seven labeled planes (far background, slanted ground, two textured boxes, a slanted textured wall, a **textureless** wall, and a **repetitive-stripe** wall, period 12 px). Each plane has disparity d(x,y)=ax+by+c; the right image is rendered by exact inverse mapping per plane with a z-buffer (largest disparity wins); disoccluded right pixels are filled with independent noise. Gaussian sensor noise σ=2 gray levels is added to both images.

Camera: focal length **f = 700 px**, baseline **B = 0.12 m** (set by me, because the data is synthetic), principal point (320, 200) px, doffs = 0. Frame: left camera, X right, Y down, Z forward, meters. Reference disparity exists at every left pixel; **occluded** pixels are those whose match falls outside the right image or is overwritten by a nearer surface (14893 px = 5.8%). **Evaluation mask (fixed for every configuration):** reference-valid and non-occluded = 241107 px. No resizing was applied; `data.resize_pair` scales f, cx, cy, doffs and disparity together (unit-tested) for real data.

![pair](../plots/synthetic_pair.png)

## 2. Correspondence experiment
Own matcher (`matchers.block_match`): for each integer d in [0, 48] (horizontal only) compare left(x,y) with right(x−d,y), aggregate |difference| (SAD) or squared difference (SSD) over a w×w box, take the arg-min. Window sizes 5, 11, 21. Comparison: OpenCV StereoBM and SGBM (fixed-point output ÷16 converted before use). Optional filters: left-right consistency (|d_L − d_R| ≤ 1), uniqueness (best ≤ 0.9·second best) and a textureless-window rejection (local variance < 25). Parameters and runtimes are in the table (single run, one CPU, wall clock).

## 3. Depth and reconstruction
Z = fB/(d+doffs); pixels with non-finite, zero or negative disparity, or rejected by a filter, are set to NaN **before** the division. Back-projection X=(u−cx)Z/f, Y=(v−cy)Z/f. Colored PLY with units in its header: `results/synthetic_own_sad_w11_lr.ply`.

![maps](../plots/synthetic_maps.png)
![cloud](../plots/synthetic_cloud.png)

The own matcher returns integer disparities, so the slanted ground shows as stair-steps (visible in the top-down view); that is quantization, not scene structure.

## 4. Quantitative evaluation and uncertainty
| config | runtime (s) | coverage % | MAE (px) | >2 px % (accepted) | >2 px % (rejected counted as errors) |
|---|---|---|---|---|---|
| own_sad_w5 | 0.040 | 99.9 | 1.23 | 7.7 | 7.8 |
| own_sad_w11 | 0.037 | 99.8 | 0.89 | 5.5 | 5.7 |
| own_sad_w21 | 0.037 | 99.3 | 0.68 | 4.1 | 4.7 |
| own_ssd_w5 | 0.037 | 99.9 | 1.35 | 8.3 | 8.4 |
| own_ssd_w11 | 0.039 | 99.8 | 1.00 | 6.0 | 6.2 |
| own_sad_w11_lr | 0.078 | 94.2 | 0.51 | 2.6 | 8.2 |
| own_sad_w11_lr_ratio_tex | 0.078 | 89.0 | 0.26 | 1.0 | 11.9 |
| cv_bm_w5 | 0.006 | 84.9 | 1.13 | 6.3 | 20.5 |
| cv_bm_w11 | 0.002 | 85.0 | 0.33 | 1.6 | 16.3 |
| cv_sgbm_w5 | 0.004 | 93.3 | 0.32 | 1.7 | 8.2 |
| cv_sgbm_w11 | 0.004 | 93.4 | 0.35 | 1.6 | 8.1 |
| cv_sgbm_w5_lr | 0.004 | 93.3 | 0.32 | 1.7 | 8.2 |

Coverage = accepted pixels / evaluation-mask pixels. MAE and the first >2 px column use accepted pixels only; the last column counts every rejected pixel as an error, so no failure is hidden. Fixed `ndisp`=0..48 everywhere.

Per-region MAE (px) / coverage:

| region | own SAD w5 MAE / cov | own SAD w11 MAE / cov | SGBM w5 MAE / cov | SAD w11+LR+ratio+texture MAE / cov |
|---|---|---|---|---|
| background | 0.14 / 100.0% | 0.10 / 99.8% | 0.02 / 91.5% | 0.02 / 97.1% |
| ground | 0.32 / 100.0% | 0.33 / 99.9% | 0.16 / 93.2% | 0.25 / 92.4% |
| box_near | 0.21 / 100.0% | 0.30 / 100.0% | 0.27 / 100.0% | 0.16 / 98.6% |
| box_mid | 0.14 / 100.0% | 0.13 / 100.0% | 0.09 / 99.7% | 0.06 / 98.3% |
| slanted_wall | 0.62 / 100.0% | 0.75 / 100.0% | 0.47 / 99.6% | 0.51 / 91.5% |
| flat_wall | 10.80 / 98.1% | 9.41 / 98.1% | 8.00 / 71.0% | 17.50 / 8.9% |
| stripes | 10.33 / 100.0% | 5.68 / 100.0% | 0.11 / 98.7% | 2.45 / 41.5% |

**Accuracy/coverage tradeoff.** Larger windows lower MAE (own SAD: 1.23 → 0.89 → 0.68 px for w=5, 11, 21) but blur depth boundaries; boundary-band MAE for w=11 is 2.69 px vs 0.76 px elsewhere. Adding the consistency, uniqueness and texture filters to w=11 cuts the >2 px rate from 5.5% to 1.0% and MAE from 0.89 to 0.26 px, but coverage drops from 99.8% to 89.0%. When rejections count as errors the filtered run is *worse* (11.9% vs 5.7% for unfiltered w=11), so the filters trade wrong answers for no answers, not for correct ones.

![tradeoff](../plots/synthetic_tradeoff.png)

**Hand calculation (f=800 px, B=0.12 m, fB = 96 m·px).** d=24: Z = 96/24 = **4.00 m**. d=12: Z = 96/12 = **8.00 m**. One pixel of disparity error: at d=24, Z(23)=4.174 m (+0.174), Z(25)=3.840 m (−0.160); at d=12, Z(11)=8.727 m (+0.727), Z(13)=7.385 m (−0.615). From dZ ≈ Z²/(fB)·δd: 0.167 m at 4 m vs 0.667 m at 8 m. Depth error grows with the **square** of distance, so halving the disparity quadruples the error; distant scenes (small d) are the least reliable, and at d near 1 px the depth is essentially unbounded. (Reproduced in `tests/test_stereo.py`.)

## 5. Reflection (demo: see README for the video link)
- **Success region:** textured fronto-parallel surfaces (background, near and mid boxes): own SAD w=11 MAE 0.30 px and 0.10 px, almost full coverage. Enough texture, a unique match, no occlusion.
- **Failure:** the textureless wall (own SAD w=5 MAE 10.80 px, 98% coverage, i.e. confidently wrong) and the repetitive stripes (w=5 MAE 10.33 px; SGBM fixes the stripes to 0.11 px because smoothness resolves the periodic ambiguity, but also fails on the flat wall at 8.00 px). Occluded strips beside each box have no valid match by construction and are excluded from the mask.
- **Justified improvement:** reject low-texture windows and inconsistent matches. On the flat wall this lowers coverage to 8.9% (honest "don't know") and lowers the error on accepted pixels, but as section 4 shows it does not raise the number of correct pixels. The cost is coverage; hole filling or SGBM-style regularization would be the next step.
- **Passive stereo vs. other methods.** Structured light projects a known pattern, which creates texture on the flat wall and breaks the repetition (it assumes a controlled projector/camera, limited range, little ambient light). Photometric stereo estimates surface normals from several lightings with a fixed camera, so it needs no correspondence (it assumes Lambertian reflectance, known lighting directions, and integration of normals gives only relative depth). Passive stereo assumes neither but needs texture, a calibrated baseline, and good lighting.

## 6. Limitations and disclosure
Synthetic data in sections 1-6: textures are random noise and the geometry is planar, which is easier than real scenes; the SGBM settings (P1/P2, uniqueness 10) are my choices, not tuned, and `cv_sgbm_w5_lr` (disp12MaxDiff=1) gave identical output to `cv_sgbm_w5` here, so I do not claim any effect of that flag. Runtimes are single runs on one laptop. Demo video must be recorded by me; none is included yet. Code written with assistance from Claude (Anthropic); OpenCV (StereoBM/SGBM, box filters), NumPy and matplotlib are the only borrowed components. Lecture connection: Utah course slides on rectification, correspondence and triangulation in `Starting Docs/`.

## 7. Real pair: Middlebury 2014 "Adirondack-perfect"
Source: Scharstein et al., *High-resolution stereo datasets with subpixel-accurate ground truth*, GCPR 2014, https://vision.middlebury.edu/stereo/data/scenes2014/ (downloaded Adirondack-perfect.zip, 102 MB). **License/terms: I have not verified a formal open license; the site publishes the data for research use, so check its terms before redistributing. The images are not committed (`data/middlebury/` is git-ignored).** Calibration from `calib.txt`: original f=4161.2 px, doffs=209.06 px, baseline 176.252 mm; resized from 2880×1988 to 640 px wide with f, cx, cy, doffs and disparity scaled by 0.222 (scaled f=924.7 px, B=0.1763 m, doffs=46.5 px, search range 0..64 px). Depth uses Z=fB/(d+doffs). Evaluation mask: finite GT disparity and not flagged occluded by a left-right check of disp0 vs disp1 (>1 px disagreement), 263903 px, fixed for all rows.

| config | runtime (s) | coverage % | MAE (px) | >2 px % (accepted) | >2 px % (rejected = errors) |
|---|---|---|---|---|---|
| own_sad_w5 | 0.058 | 95.0 | 11.28 | 65.9 | 67.6 |
| own_sad_w11 | 0.059 | 95.1 | 8.92 | 51.9 | 54.3 |
| own_sad_w21 | 0.057 | 95.3 | 6.96 | 39.3 | 42.1 |
| own_ssd_w5 | 0.058 | 95.6 | 10.51 | 61.2 | 62.9 |
| own_ssd_w11 | 0.059 | 95.8 | 7.89 | 45.1 | 47.4 |
| own_sad_w11_lr | 0.118 | 52.7 | 5.47 | 31.5 | 63.9 |
| own_sad_w11_lr_ratio_tex | 0.119 | 22.6 | 2.42 | 11.9 | 80.1 |
| cv_bm_w5 | 0.003 | 69.3 | 2.02 | 10.7 | 38.2 |
| cv_bm_w11 | 0.002 | 74.5 | 1.07 | 5.0 | 29.2 |
| cv_sgbm_w5 | 0.005 | 87.0 | 0.83 | 4.0 | 16.4 |
| cv_sgbm_w11 | 0.005 | 86.5 | 1.05 | 5.6 | 18.4 |
| cv_sgbm_w5_lr | 0.005 | 87.0 | 0.83 | 4.0 | 16.4 |

The own matcher is much worse on this real scene than on the synthetic one (w=11 SAD MAE 8.92 px vs 0.89 px): real surfaces are slanted and curved, have repeated and weakly textured regions, and cover a wider disparity range, so a fixed fronto-parallel window and a winner-take-all choice break. OpenCV SGBM (w=5) reaches MAE 0.83 px at 87.0% coverage. Rejecting pixels in the own matcher trades coverage (22.6%) for MAE (2.42 px), but with rejected pixels counted as errors it is the worst row (80.1%). The synthetic results therefore overstate how well the simple matcher transfers. Figures: `plots/middlebury_maps.png`, `plots/middlebury_cloud.png`, point cloud `results/middlebury_own_sad_w11_lr.ply`. Single scene, single run: this is one real-scene check, not a benchmark.

![real maps](../plots/middlebury_maps.png)
![real cloud](../plots/middlebury_cloud.png)
