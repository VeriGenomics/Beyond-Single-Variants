#!/usr/bin/env bash
set -euo pipefail
PY=${CONDA_ENVS}/analysis/bin/python
"$PY" 15_convergence_audit.py --combine
"$PY" 17_robust_inner_refit.py --combine
