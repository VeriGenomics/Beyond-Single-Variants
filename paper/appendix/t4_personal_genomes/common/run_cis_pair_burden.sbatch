#!/bin/bash
#SBATCH --job-name=t4_cis_burden
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --partition=PARTITION
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
${CONDA_ENVS}/analysis/bin/python \
  "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/t4_personal_genomes/common/compute_cis_pair_burden.py" 2>&1 | grep -v "^\[W::"
