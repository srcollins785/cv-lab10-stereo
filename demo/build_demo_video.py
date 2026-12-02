"""Build demo/Lab10_Demo.mp4. Frames = real captured command output + the figures the pipeline wrote.
Narration = macOS `say` (synthetic voice) reading the script; numbers are read from results/*.csv.
Usage: python demo/build_demo_video.py   (runs demo/run_demo.sh to capture real output first)"""
import csv, json, subprocess, tempfile, textwrap, pathlib, sys
from PIL import Image, ImageDraw, ImageFont
ROOT = pathlib.Path(__file__).resolve().parents[1]
import os
RATE = os.environ.get("DEMO_RATE", "105")   # `say -r` is coarse: values below ~105 sound identical (~154 wpm)
TEMPO = os.environ.get("DEMO_TEMPO", "1.05")  # extra slow-down applied with ffmpeg atempo (pitch preserved)   # words per minute for `say`
OUT = ROOT / "demo" / os.environ.get("DEMO_OUT", "Lab10_Demo.mp4")
W, H = 1920, 1080
MONO, SANS = "/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Helvetica.ttc"
fnt = lambda p, s, i=0: ImageFont.truetype(p, s, index=i)
F_T, F_B, F_M, F_S = fnt(SANS, 64, 1), fnt(SANS, 34), fnt(MONO, 25), fnt(SANS, 28)
BG, INK, DIM, TBG, TINK = (252, 252, 251), (11, 11, 11), (82, 81, 78), (26, 26, 25), (232, 232, 228)

# ---- capture real output of the pipeline
cap = subprocess.run(["/bin/zsh", str(ROOT / "demo" / "run_demo.sh")], cwd=ROOT, capture_output=True, text=True)
assert cap.returncode == 0, cap.stderr[-2000:]
log = cap.stdout.splitlines()

rd = lambda f: list(csv.DictReader(open(ROOT / "results" / f)))
syn = {r["config"]: r for r in rd("synthetic_results.csv")}
reg = {(r["region"], r["config"]): r for r in rd("synthetic_per_region.csv")}
mid = {r["config"]: r for r in rd("middlebury_results.csv")}
x = lambda v, n=1: f"{float(v):.{n}f}"

def card(title, lines, sub=None):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.text((120, 140), title, font=F_T, fill=INK)
    y = 280
    for l in lines:
        for w in textwrap.wrap(l, 80) or [""]:
            d.text((120, y), w, font=F_B, fill=DIM); y += 52
        y += 14
    if sub: d.text((120, H - 90), sub, font=F_S, fill=DIM)
    return im

def terminal(lines, title):
    im = Image.new("RGB", (W, H), TBG); d = ImageDraw.Draw(im)
    d.text((60, 30), title, font=F_S, fill=(150, 150, 143))
    y = 90
    for l in lines[-30:]:
        d.text((60, y), l[:150], font=F_M, fill=TINK); y += 32
    return im

def figure(path, caption):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    p = Image.open(path).convert("RGB"); p.thumbnail((W - 160, H - 190))
    im.paste(p, ((W - p.width) // 2, 40))
    d.text((80, H - 120), caption, font=F_B, fill=INK)
    return im

fB = 800 * 0.12
exp_lines = [l for l in log if l.startswith(("own_", "cv_"))][:12]
term_main = ["$ ./demo/run_demo.sh", "== synthetic pair + ground truth"] + [l for l in log if "occluded" in l][:1] + \
            ["== matchers + evaluation (synthetic)"] + exp_lines + ["== tests"] + [l for l in log if "passed" in l][:1]
term_real = ["$ scripts/run_experiment.py middlebury data/middlebury/Adirondack-perfect"] + \
            [l for l in log if l.startswith(("own_", "cv_"))][12:]

segs = [
 (card("Lab 10: stereo disparity, depth and point cloud", ["Samuel Collins · Computer Vision · Clark Atlanta University",
      "Rectified pair to disparity map, depth map and colored 3D point cloud"]),
  "This is Lab 10: a small stereo pipeline that turns a rectified image pair into a disparity map, a depth map and a colored three D point cloud. I'm Samuel Collins."),
 (terminal(term_main, "demo/run_demo.sh  (real captured output)"),
  "Step one generates a synthetic pair with exact ground truth. The focal length is seven hundred pixels and the baseline is zero point twelve meters, chosen by me because the data is synthetic. Then my own S A D and S S D block matcher runs, searching only horizontal disparities zero to forty eight, next to OpenCV's block matcher and S G B M. Every configuration reports runtime, coverage, error, and the share of pixels off by more than two pixels. The tests pass."),
 (figure(ROOT / "plots/synthetic_maps.png", "Synthetic pair: disparity (px), ground truth, error, depth (m), invalid mask, occlusion mask"),
  f"Here are the disparity with its scale, the ground truth, the error, the depth map in meters, the rejected pixel mask, and the occlusion mask excluded from evaluation. Success: on the textured boxes my matcher with an eleven pixel window has about {x(reg[('box_near','own_sad_w11')]['mae_px'],1)} pixel error with full coverage. Failure: the flat gray wall and the striped wall. With a five pixel window my matcher is off by about {x(reg[('flat_wall','own_sad_w5')]['mae_px'],0)} pixels on the flat wall and {x(reg[('stripes','own_sad_w5')]['mae_px'],0)} on the stripes, and it returns an answer for {x(reg[('flat_wall','own_sad_w5')]['coverage_pct'],0)} percent of the flat wall, so it is confidently wrong. S G B M fixes the stripes, down to {x(reg[('stripes','cv_sgbm_w5')]['mae_px'],2)} pixel, because smoothness resolves the repeated pattern, but it also fails on the flat wall."),
 (figure(ROOT / "plots/synthetic_cloud.png", "Point cloud, two views (axes in meters: X right, Z forward, minus Y up)"),
  "This is the point cloud, two views, axes in meters. The stair steps on the ground are integer disparities from my matcher, not scene structure."),
 (card("Hand calculation: f = 800 px, B = 0.12 m", [f"Z = fB/d = {fB:.0f} / d",
      f"d = 24  ->  Z = {fB/24:.2f} m;   d = 12  ->  Z = {fB/12:.2f} m",
      f"1 px error at d=24: +{fB/23-4:.3f} / {fB/25-4:.3f} m;  at d=12: +{fB/11-8:.3f} / {fB/13-8:.3f} m",
      "dZ ~ Z^2/(fB) * dd: error grows with the square of distance"]),
  f"By hand, with f eight hundred and B zero point twelve: disparity twenty four gives four meters, and twelve gives eight meters. One pixel of disparity error changes the depth by about {fB/23-4:.2f} meters at four meters, but about {fB/11-8:.2f} meters at eight meters. Error grows with the square of distance, so far scenes are the least reliable."),
 (terminal(term_real, "real pair: Middlebury Adirondack-perfect"),
  f"I also ran one real pair, Middlebury Adirondack. My simple matcher with an eleven pixel window has about {x(mid['own_sad_w11']['mae_px'],0)} pixels of error, while S G B M gets {x(mid['cv_sgbm_w5']['mae_px'],1)} pixel at {x(mid['cv_sgbm_w5']['coverage_pct'],0)} percent coverage. So the synthetic result overstates how well the simple matcher transfers."),
 (figure(ROOT / "plots/middlebury_maps.png", "Real pair (Middlebury 2014, Adirondack-perfect)"),
  "The improvement I tested is to reject low texture and inconsistent matches. That cuts error on the accepted pixels but lowers coverage, so it is a trade, not a free win."),
 (card("Comparison and repository", ["Structured light projects a known pattern, creating texture on flat or repeated surfaces; it assumes a controlled projector and limited ambient light.",
      "Photometric stereo uses lighting changes to get surface normals; it assumes Lambertian surfaces and known light directions.",
      "Passive stereo needs only two cameras, but needs texture.",
      "Code, report, point clouds, tests: github.com/srcollins785/cv-lab10-stereo"]),
  "Compared with structured light, which projects a pattern to create texture and needs a controlled projector, and photometric stereo, which uses lighting changes and assumes Lambertian surfaces, passive stereo needs only two cameras but needs texture. The code, report, point clouds and tests are in the GitHub repo."),
]

tmp = pathlib.Path(tempfile.mkdtemp(prefix="lab10demo_"))
sh = lambda *a: subprocess.run(list(map(str, a)), check=True)
probe = lambda f: float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)],
                                       capture_output=True, text=True).stdout)
frames, wavs, words, speech = [], [], 0, 0.0
for i, (img, text) in enumerate(segs):
    png, aif, wav = tmp / f"s{i}.png", tmp / f"s{i}.aiff", tmp / f"s{i}.wav"
    img.save(png)
    sh("say", "-v", "Samantha", "-r", RATE, "-o", aif, text)
    # one uniform audio format for every segment: 44.1 kHz stereo PCM, 1.5 s of silence after each
    sh("ffmpeg", "-y", "-loglevel", "error", "-i", aif, "-ar", 44100, "-ac", 2, "-af", f"atempo={TEMPO},apad=pad_dur=0.8", wav)
    d = probe(wav); frames.append((png, d)); wavs.append(wav)
    words += len(text.split()); speech += probe(wav) - 0.8
vids = []
for i, (png, d) in enumerate(frames):       # one exact-length clip per slide, then concatenate and mux with the audio
    v = tmp / f"v{i}.mp4"
    sh("ffmpeg", "-y", "-loglevel", "error", "-loop", 1, "-framerate", 10, "-i", png, "-t", f"{d:.3f}",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", v)
    vids.append(v)
(tmp / "v.txt").write_text("".join(f"file '{v}'\n" for v in vids))
(tmp / "a.txt").write_text("".join(f"file '{w}'\n" for w in wavs))
sh("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", 0, "-i", tmp / "a.txt", tmp / "audio.wav")
sh("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", 0, "-i", tmp / "v.txt", "-c", "copy", tmp / "video.mp4")
sh("ffmpeg", "-y", "-loglevel", "error", "-i", tmp / "video.mp4", "-i", tmp / "audio.wav", "-map", "0:v", "-map", "1:a",
   "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", OUT)
vol = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(OUT), "-af", "volumedetect", "-vn", "-f", "null", "-"], capture_output=True, text=True).stderr
print(f"wrote {OUT} duration {probe(OUT):.1f}s; narration {words} words in {speech:.0f}s of speech = {60*words/speech:.0f} wpm")
print([l.strip() for l in vol.splitlines() if "mean_volume" in l or "max_volume" in l])
