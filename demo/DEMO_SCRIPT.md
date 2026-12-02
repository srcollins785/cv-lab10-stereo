# Demo script (target 2:30; hard limits 2:00-3:00)

Record the screen with QuickTime (File > New Screen Recording) plus your voice. Before recording: `cd` to the repo root,
clear the terminal, increase font size, and have `plots/synthetic_maps.png`, `plots/synthetic_cloud.png`,
`plots/middlebury_maps.png` open in Preview in that order. Rehearse once; `demo/run_demo.sh` takes about 15 s.

| Time | On screen | Say |
|---|---|---|
| 0:00-0:15 | Terminal at repo root, `ls` | "This is Lab 10: a small stereo pipeline that turns a rectified image pair into a disparity map, a depth map and a colored 3D point cloud. I'm Samuel Collins." |
| 0:15-0:45 | Run `./demo/run_demo.sh`; let the first steps scroll, point at the table | "Step one generates a synthetic pair with exact ground truth: f is 700 pixels, baseline 0.12 meters, chosen by me because the data is synthetic. Then my own SAD and SSD block matcher runs, searching only horizontal disparities 0 to 48, next to OpenCV's block matcher and SGBM. Every configuration reports runtime, coverage, mean absolute error and the share of pixels off by more than two pixels. Tests pass, including the hand calculation." |
| 0:45-1:15 | Preview: `synthetic_pair.png`, then `synthetic_maps.png` | "Here are the input pair, the disparity with its scale in pixels, the ground truth, the error, the depth map in meters from Z equals f B over d, the rejected-pixel mask, and the occlusion mask that's excluded from evaluation. **Success:** on the textured boxes my matcher with an 11-pixel window has about 0.3 pixel error with full coverage." |
| 1:15-1:45 | Same figure, point at the two walls; then `synthetic_cloud.png` | "**Failure:** the flat gray wall and the striped wall. With a 5-pixel window my matcher is off by about 10 pixels on both, and it returns an answer for 98 percent of the flat wall, so it is confidently wrong. OpenCV's SGBM fixes the stripes, down to 0.11 pixel, because smoothness resolves the repeated pattern, but it also fails on the flat wall. This is the point cloud, two views, axes in meters; the stair-steps on the ground are integer disparities." |
| 1:45-2:10 | `report/Report.pdf` hand-calculation paragraph, or say it over the terminal | "By hand, with f 800, B 0.12: disparity 24 gives 4 meters, 12 gives 8 meters. One pixel of disparity error changes the depth by about 0.17 meters at 4 meters but about 0.7 meters at 8 meters: error grows with the square of distance, so far scenes are the least reliable." |
| 2:10-2:35 | `middlebury_maps.png` | "I also ran one real pair, Middlebury Adirondack. My simple matcher drops to about 9 pixels error, SGBM gets 0.8 pixel at 87 percent coverage. So the synthetic result overstates how well the simple matcher transfers. **Improvement:** reject low-texture and inconsistent matches; that cuts error on accepted pixels but lowers coverage, so it is a trade, not a free win." |
| 2:35-2:50 | Slide or report section 5 | "Compared with structured light, which projects a pattern to create texture and needs a controlled projector, and photometric stereo, which uses lighting changes and assumes Lambertian surfaces, passive stereo needs only two cameras but needs texture. The code, report, point clouds and tests are in the GitHub repo." |

## Before you record
- The numbers above come from `results/synthetic_results.csv`, `synthetic_per_region.csv` and `middlebury_results.csv`; if you change code and re-run, re-check them.
- Don't type any password or token on screen. The Middlebury data is not in the repo, but `data/middlebury/Adirondack-perfect` must exist locally for step 5 of the script (it does on this Mac).
- Upload the video somewhere your instructor can open it and put the link under "Demo video" in `README.md`.
