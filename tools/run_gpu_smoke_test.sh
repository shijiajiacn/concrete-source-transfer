#!/usr/bin/env bash
set -euo pipefail
cd /home/jt/projects/deep-learning
mkdir -p concrete-cp/logs concrete-cp/results
.venv/bin/python concrete-cp/tools/gpu_smoke_test.py \
    > concrete-cp/logs/gpu_smoke_test.log 2>&1
