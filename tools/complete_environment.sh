#!/usr/bin/env bash
set -euo pipefail
cd /home/jt/projects/deep-learning
export MPLCONFIGDIR=/home/jt/projects/deep-learning/concrete-cp/env/matplotlib-cache
mkdir -p concrete-cp/logs concrete-cp/env concrete-cp/results
.venv/bin/python -c 'import json,os,datetime; from pathlib import Path; Path("concrete-cp/results/environment_job_state.json").write_text(json.dumps({"pid":os.getppid(),"started_at_utc":datetime.datetime.now(datetime.timezone.utc).isoformat()}))'
.venv/bin/python concrete-cp/tools/progress.py
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
.venv/bin/pip install --cache-dir concrete-cp/env/pip-cache \
  'xgboost==3.0.5' lightgbm catboost gpytorch pymoo optuna shap seaborn umap-learn statsmodels \
  > concrete-cp/logs/install_models.log 2>&1
.venv/bin/pip check > concrete-cp/logs/pip_check.log 2>&1
.venv/bin/python -u concrete-cp/tools/gpu_backend_check.py \
  > concrete-cp/logs/gpu_backend_check.log 2>&1
.venv/bin/pip freeze > concrete-cp/env/requirements.lock.txt
.venv/bin/python concrete-cp/tools/capture_environment.py
date -u +%FT%TZ > concrete-cp/results/environment_job_completed.txt
