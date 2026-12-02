# Lab 10 plan: Stereo pipeline (disparity, depth, point cloud)

## Context
Lab 10 asks for a small reproducible stereo pipeline: rectified pair -> disparity -> depth -> colored PLY, with quantitative evaluation, a 2-3 min demo, a 3-5 page PDF report and a GitHub repo (100 marks, six sections). `Assignment 10/` currently holds only `Starting Docs/` (brief RTF + 8 Utah lecture PDFs). Labs 5-9 share one proven layout, reused here: `src/` package + `tests/` + `scripts/` + `results/` CSV/JSON + `plots/` + generated PDF report (md -> html -> pdf, see `Assignment 7/.../scripts/generate_report.py`) + README with pinned versions and exact commands, hand calculations written first (Lab 6), shared fixed eval set and per-config CSV (Lab 7), `PLAN.md` at root (Lab 9), honest limitations section.

Decision made with user: **both** data sources. Synthetic = controlled main experiment; one real Middlebury 2014 pair = real-scene validation. Never claim real validation from synthetic.

## Layout (inside `Assignment 10/`, python3.12 venv, pinned requirements like Lab 9)
- `src/stereo3d/`: `data.py` (load/resize pair + calib, scale f, cx, cy, disparity consistently; masks), `synthetic.py` (render pair), `matchers.py` (own SAD/SSD + OpenCV StereoBM/SGBM wrappers), `geometry.py` (depth, back-projection, PLY export), `evaluate.py` (MAE, bad-2px, coverage, masks), `viz.py`.
- `scripts/`: `make_synthetic.py`, `prepare_middlebury.py` (download/prep steps; no raw data committed if license unclear), `run_experiment.py` (all configs -> `results/*.csv/json`), `make_plots.py`, `generate_report.py`, `make_demo.sh`.
- `tests/`, `README.md`, `requirements.txt`, `report/`, `results/`, `data/`, `demo/`.

## Steps mapped to the rubric
1. **Data and geometry (15)**: Synthetic: random-texture background + several fronto-parallel/slanted planes at known depths, rendered by forward-warping with known f (px), B (m), cx, cy; compute exact disparity, depth, occlusion mask (left pixels whose match falls outside right image or is overwritten) and valid-reference mask; ~640 px wide. Real: Middlebury 2014 pair (parse `calib.txt`: cam0 f, doffs, baseline mm, `disp0.pfm`); resize to ~640 wide scaling f, cx, cy, disparities, GT; convert baseline to meters; note doffs (principal-point offset, so Z=fB/(d+doffs)). Cite dataset and license (verify terms before claiming "publicly licensed"; user downloads it). Document coordinate convention (X right, Y down, Z forward, left-camera frame) and valid mask.
2. **Correspondence (25)**: Own vectorized SAD/SSD matcher over horizontal range [0, dmax] only, tested on a small crop/ROI (full image if fast); window sizes 5 and 11 at minimum (+ 21 optional); comparison with OpenCV StereoBM and/or SGBM. Fixed data and eval regions; record params and runtime per config. Failure analysis from error maps by region: textureless, repetitive texture (add a periodic stripe patch to the synthetic scene), occlusion, depth boundaries.
3. **Depth and reconstruction (20)**: Z = f(B)/(d + doffs) (zero for synthetic); mask invalid/zero/low-confidence disparity (left-right consistency check, uniqueness/cost-ratio, textureless check) before dividing; OpenCV SGBM output /16 documented. Back-project with intrinsics X=(u-cx)Z/f, Y=(v-cy)Z/f; write colored ASCII PLY (axes/units in header comments). Figures: input pair, disparity with colorbar, depth with units, invalid mask, two point-cloud views (matplotlib renders).
4. **Evaluation (20)**: Disparity MAE and % error > 2 px on exact mask = reference-valid & non-occluded (also report with occluded pixels as a second labeled mask); coverage = accepted / reference-valid; runtime for every config; failures counted, never dropped. Comparison table across window size x method x confidence filtering, plus accuracy/coverage tradeoff plot. Hand calc first (in report and a test): f=800, B=0.12: d=24 -> Z=4.00 m; d=12 -> 8.00 m; one-pixel uncertainty: Z(23)=4.174 (+0.174 m), Z(25)=3.84 (-0.16 m); at d=12: 11->8.727 (+0.727), 13->7.385 (-0.615); dZ ~ Z^2/(fB) dd = 0.167 m at 4 m, 0.667 m at 8 m (error grows with Z^2). Tests assert code reproduces these.
5. **Demo and reflection (10)**: `make_demo.sh` runs the script and a screen recording (QuickTime/ffmpeg) of 2-3 min: run, maps, rotating point cloud. One success region, one failure (e.g. repetitive or occluded), one justified improvement (e.g. left-right check, SGBM smoothness, or subpixel refinement, measured). Short comparison to structured light (active texture fixes textureless/repetitive failures, needs projector/known pattern) and photometric stereo (normals from lighting, not triangulation; Lambertian/known light assumptions).
6. **Reproducibility (10)**: README with exact commands, versions, seeds; results table CSV; PLY; 3-5 page PDF report generated from saved outputs (numbers pulled programmatically, with a consistency test); citations for any borrowed code; AI-assistance disclosure; small synthetic data committed, Middlebury via download steps; video link in README. `.gitignore`, then GitHub repo (user's account; confirm before pushing).

## Early reading (before coding)
Skim `Starting Docs` PDFs: Rectification, correspondence, stereo-triangulation, Camera Calibration, StructuredLight, Photometric-Stereo; cite slide numbers in the report like Lab 9.

## Verification
- `pytest -q tests`: hand-calc depth, scaling consistency on resize (f, cx, disparity), SAD matcher recovers a known uniform shift, PLY header/point count, mask logic, report numbers equal saved CSV.
- Run `scripts/run_experiment.py` end to end; inspect figures; check synthetic MAE near 0 on textured planes and rising on the repetitive patch.
- Open PLY in MeshLab/Open3D or matplotlib to confirm geometry.
- Confirm PDF length 3-5 pages and demo duration 2-3 min.

## Open items for the user
- Download the Middlebury 2014 pair (e.g. Adirondack quarter/half-size) and confirm its terms; demo recording and GitHub push are theirs to approve.
