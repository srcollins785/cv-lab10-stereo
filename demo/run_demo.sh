#!/bin/zsh
# Runs the whole pipeline in ~15 s so the demo shows real output. Run from the repo root.
set -e
PY=.venv/bin/python
echo "== 1. synthetic pair + ground truth"; $PY scripts/make_synthetic.py
echo "== 2. matchers + evaluation (synthetic)"; $PY scripts/run_experiment.py synthetic
echo "== 3. maps and PLY"; $PY scripts/make_plots.py synthetic own_sad_w11_lr
echo "== 4. tests"; $PY -m pytest -q tests
echo "== 5. real Middlebury pair"; $PY scripts/run_experiment.py middlebury data/middlebury/Adirondack-perfect
