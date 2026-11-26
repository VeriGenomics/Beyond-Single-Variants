#!/usr/bin/env bash
set -euo pipefail

ROOT=${PROJECT_ROOT}
ZS_SCRIPTS="${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/zero_shot/s2f_enformer_borzoi_alphagenome/scripts"
SBATCH=${ZS_SCRIPTS}/run_siraj_full_alphagenome_pt_predictions.sbatch

sbatch --array=0-999%1 --export=ALL,TASK_OFFSET=2000 "${SBATCH}"
sbatch --array=0-999%1 --export=ALL,TASK_OFFSET=3000 "${SBATCH}"
sbatch --array=0-851%1 --export=ALL,TASK_OFFSET=4000 "${SBATCH}"
