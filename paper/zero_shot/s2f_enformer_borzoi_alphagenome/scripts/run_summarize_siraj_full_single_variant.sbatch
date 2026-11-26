#!/bin/bash
#SBATCH --job-name=siraj_sv_plot
#SBATCH --partition=PARTITION
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail
ZS_SCRIPTS="${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/zero_shot/s2f_enformer_borzoi_alphagenome/scripts"

export MPLCONFIGDIR=/tmp/matplotlib-${SLURM_JOB_ID}
mkdir -p "${MPLCONFIGDIR}"

${CONDA_ENVS}/analysis/bin/python \
  ${ZS_SCRIPTS}/summarize_siraj_full_variant_predictions.py
