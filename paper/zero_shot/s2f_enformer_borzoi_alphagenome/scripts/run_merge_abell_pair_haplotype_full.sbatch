#!/usr/bin/env bash
#SBATCH --job-name=merge_abell_pairhap
#SBATCH --partition=PARTITION
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail

ROOT=${PROJECT_ROOT}
ZS_SCRIPTS="${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/zero_shot/s2f_enformer_borzoi_alphagenome/scripts"
PY=${CONDA_ENVS}/analysis/bin/python

"${PY}" "${ZS_SCRIPTS}/merge_abell_pair_haplotype_full_predictions.py"
