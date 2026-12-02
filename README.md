# Lab 10: stereo disparity, depth and point cloud

Samuel Collins · Computer Vision · Clark Atlanta University.

Rectified stereo pair → own SAD/SSD block matcher (+ OpenCV BM/SGBM) → disparity → Z=fB/(d+doffs) → colored PLY.
Synthetic pair = controlled experiment; one real Middlebury 2014 pair (Adirondack-perfect) = real-scene check (report section 7). See `report/Report.pdf` (source `report/Report.md`).

## Setup (python3.12, tested on macOS)
    python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

## Run
    .venv/bin/python scripts/make_synthetic.py                     # writes data/synthetic/ (images, GT, calib.json)
    .venv/bin/python scripts/run_experiment.py synthetic           # results/synthetic_*.csv|json|npz
    .venv/bin/python scripts/make_plots.py synthetic own_sad_w11_lr   # plots/ and results/synthetic_own_sad_w11_lr.ply
    .venv/bin/python scripts/generate_report.py                    # report/Report.{md,html,pdf} from saved results
    .venv/bin/python -m pytest -q tests

## Real pair (Middlebury 2014 Adirondack-perfect) — run
Downloaded from https://vision.middlebury.edu/stereo/data/scenes2014/zip/Adirondack-perfect.zip (102 MB, git-ignored); download one scene (e.g. Adirondack, perfect-calibration set) from https://vision.middlebury.edu/stereo/data/scenes2014/ into
`data/middlebury/<scene>/` (needs `im0.png im1.png calib.txt disp0.pfm`, optional `disp1.pfm`), check the site's terms of use
before citing it as "publicly licensed", then:

    .venv/bin/python scripts/run_experiment.py middlebury data/middlebury/<scene>
    .venv/bin/python scripts/make_plots.py middlebury data/middlebury/<scene> own_sad_w11_lr

Images are resized to 640 px wide with f, cx, cy, doffs and disparity scaled together; baseline is read from `calib.txt` (mm → m).

## Demo video
[`demo/Lab10_Demo.mp4`](demo/Lab10_Demo.mp4) (2:58). Narrated with the macOS synthetic "Samantha" voice, not a human recording; frames are real captured output and the saved figures. Rebuild: `.venv/bin/python demo/build_demo_video.py` (needs ffmpeg; re-runs the pipeline).

## Layout
`src/stereo3d/`: `synthetic.py`, `data.py`, `matchers.py`, `geometry.py`, `evaluate.py`. `PLAN.md` is the working plan.

## Still to do before submitting
- Create the GitHub repo and push (not done); AI-assistance disclosure is in the report.
