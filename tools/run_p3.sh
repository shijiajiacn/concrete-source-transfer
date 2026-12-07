#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/jt/projects/deep-learning/concrete-cp
PY=/home/jt/projects/deep-learning/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR="$ROOT/env/matplotlib-cache"
export PYTHONUNBUFFERED=1
cd "$ROOT"
exec 9>"$ROOT/logs/p3_training.lock"
flock -n 9 || { echo 'P3 runner is already active'; exit 1; }
"$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
"$PY" tools/run_p3.py
"$PY" tools/run_p3_random_calibration.py
"$PY" tools/evaluate_p3.py
"$PY" tools/render_gate3.py
"$PY" tools/p3_progress.py
