#!/bin/bash
#SBATCH --job-name=xcell_C2
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --partition=PARTITION
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
${CONDA_ENVS}/analysis/bin/python "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/cross_cell_type_control/scripts/C2_reference_and_figure.py"
