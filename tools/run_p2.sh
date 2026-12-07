#!/usr/bin/env bash
set -euo pipefail
cd /home/jt/projects/deep-learning
export MPLCONFIGDIR=/home/jt/projects/deep-learning/concrete-cp/env/matplotlib-cache
.venv/bin/python concrete-cp/tools/p2_prepare.py
.venv/bin/python concrete-cp/tools/p2_plot_tables.py
.venv/bin/python concrete-cp/tools/validate_p2.py
.venv/bin/python concrete-cp/tools/check_assumptions.py
.venv/bin/python concrete-cp/tools/generate_data_numbers.py
.venv/bin/python concrete-cp/tools/render_gate2.py
.venv/bin/python concrete-cp/tools/progress.py
