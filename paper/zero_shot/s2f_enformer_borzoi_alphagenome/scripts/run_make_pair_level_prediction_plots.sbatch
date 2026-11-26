#!/bin/bash
#SBATCH --job-name=pair_lvl_plots
#SBATCH --partition=PARTITION
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail
ZS_SCRIPTS="${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/zero_shot/s2f_enformer_borzoi_alphagenome/scripts"

cd ${PROJECT_ROOT}
mkdir -p logs /tmp/mplconfig_pair_level

MPLCONFIGDIR=/tmp/mplconfig_pair_level \
${CONDA_ENVS}/analysis/bin/python \
  ${ZS_SCRIPTS}/make_pair_level_prediction_plots.py
