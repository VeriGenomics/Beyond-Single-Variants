#!/bin/bash
#SBATCH --job-name=t4_exp1
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --partition=PARTITION
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.log

set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${CONDA_ENVS}/analysis/bin/python
$PY "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/t4_personal_genomes/02_direct_nonadditivity/scripts/exp1_direct_nonadditivity.py"
