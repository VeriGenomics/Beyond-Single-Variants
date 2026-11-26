#!/bin/bash
#SBATCH --job-name=common_sets
#SBATCH --partition=PARTITION
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/common_sets.%j.out
#SBATCH --error=logs/common_sets.%j.err

set -euo pipefail
PY=${CONDA_ENVS}/analysis/bin/python
SCRIPT_DIR="${CODE_DIR:-$SLURM_SUBMIT_DIR}"  # submit from analysis/scripts/
export MPLCONFIGDIR=/tmp/matplotlib-${SLURM_JOB_ID}
cd "${SCRIPT_DIR}"
echo "[$(date)] building common sets"
"${PY}" 00_build_common_sets.py
echo "[$(date)] done"
