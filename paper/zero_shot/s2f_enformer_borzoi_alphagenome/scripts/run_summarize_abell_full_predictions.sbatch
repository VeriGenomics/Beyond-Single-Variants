#!/usr/bin/env bash
#SBATCH --job-name=sum_abellfull
#SBATCH --partition=PARTITION
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail

ROOT=${PROJECT_ROOT}
ZS_SCRIPTS="${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/zero_shot/s2f_enformer_borzoi_alphagenome/scripts"
PY=${CONDA_ENVS}/analysis/bin/python

export MPLCONFIGDIR=/tmp/matplotlib-${SLURM_JOB_ID}
mkdir -p "${MPLCONFIGDIR}"

"${PY}" "${ZS_SCRIPTS}/summarize_abell_full_variant_predictions.py"
