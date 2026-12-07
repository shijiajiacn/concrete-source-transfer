#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/jt/projects/deep-learning/concrete-cp
PY=/home/jt/projects/deep-learning/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR="$ROOT/env/matplotlib-cache" PYTHONUNBUFFERED=1
cd "$ROOT"
exec 7>"$ROOT/logs/p3_corrected.lock"
flock -n 7 || exit 1
"$PY" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
"$PY" tools/run_p3_random_calibration.py >> logs/p3_randomcal.log 2>&1 &
random_pid=$!
"$PY" tools/run_p3_supported.py >> logs/p3_supported.log 2>&1 &
supported_pid=$!
random_code=0
supported_code=0
wait "$random_pid" || random_code=$?
wait "$supported_pid" || supported_code=$?
if (( random_code != 0 || supported_code != 0 )); then
    echo "Incomplete jobs: randomcal=$random_code supported=$supported_code"
    exit 1
fi
"$PY" tools/evaluate_p3.py --supported-inputs
"$PY" tools/render_gate3.py
"$PY" tools/p3_progress.py
