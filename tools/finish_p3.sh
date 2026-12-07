#!/usr/bin/env bash
# Independent, idempotent postprocessing entrypoint for the long GPU run.
set -euo pipefail
ROOT=/home/jt/projects/deep-learning/concrete-cp
PY=/home/jt/projects/deep-learning/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR="$ROOT/env/matplotlib-cache" PYTHONUNBUFFERED=1
cd "$ROOT"
exec 8>"$ROOT/logs/p3_finish.lock"
flock -n 8 || { echo 'P3 postprocessing already active'; exit 1; }
"$PY" tools/evaluate_p3.py
"$PY" tools/render_gate3.py
"$PY" tools/p3_progress.py
