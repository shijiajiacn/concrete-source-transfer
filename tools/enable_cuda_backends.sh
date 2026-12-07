#!/usr/bin/env bash
set -euo pipefail
cd /home/jt/projects/deep-learning
export MPLCONFIGDIR=/home/jt/projects/deep-learning/concrete-cp/env/matplotlib-cache
.venv/bin/python -c 'import torch; assert torch.cuda.is_available()'
.venv/bin/python -c 'from pathlib import Path; import json,os; Path("concrete-cp/results/cuda_upgrade_state.json").write_text(json.dumps({"pid":os.getppid(),"status":"running","stage":"install_build_tools"}))'
.venv/bin/pip install --cache-dir concrete-cp/env/pip-cache cmake ninja cupy-cuda12x pypdf
.venv/bin/python concrete-cp/tools/prepare_cuda_sdk.py
CCP_CUDA_ROOT=/home/jt/projects/deep-learning/concrete-cp/env/cuda-build/sdk
export PATH="/home/jt/projects/deep-learning/.venv/bin:$CCP_CUDA_ROOT/bin:$PATH"
export CUDA_HOME="$CCP_CUDA_ROOT"
export CUDAToolkit_ROOT="$CCP_CUDA_ROOT"
export CUDACXX="$CCP_CUDA_ROOT/bin/nvcc"
export CMAKE_BUILD_PARALLEL_LEVEL=4
export LD_LIBRARY_PATH="$CCP_CUDA_ROOT/lib:${LD_LIBRARY_PATH:-}"
.venv/bin/python -c 'from pathlib import Path; import json,os; Path("concrete-cp/results/cuda_upgrade_state.json").write_text(json.dumps({"pid":os.getppid(),"status":"running","stage":"build_lightgbm_cuda"}))'
.venv/bin/pip install --cache-dir concrete-cp/env/pip-cache --no-binary=lightgbm --force-reinstall --no-deps \
  --config-settings=cmake.define.USE_CUDA=ON \
  --config-settings=cmake.define.USE_NCCL=OFF \
  --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=86 \
  lightgbm==4.6.0
.venv/bin/python -u concrete-cp/tools/gpu_backend_check.py --backend lightgbm --output results/lightgbm_cuda_check.json
.venv/bin/pip check
.venv/bin/pip freeze > concrete-cp/env/requirements.lock.txt
.venv/bin/python concrete-cp/tools/capture_environment.py
.venv/bin/python -c 'from pathlib import Path; import json; Path("concrete-cp/results/cuda_upgrade_state.json").write_text(json.dumps({"status":"build_and_check_completed","result":"results/lightgbm_cuda_check.json"}))'
