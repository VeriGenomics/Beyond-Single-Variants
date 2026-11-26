#!/bin/bash
#SBATCH --job-name=t4_exp3
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --partition=PARTITION
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
${CONDA_ENVS}/analysis/bin/python "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/t4_personal_genomes/04_cis_signal_stratification/scripts/exp3_cis_signal.py"
