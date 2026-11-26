#!/usr/bin/env bash
#SBATCH --job-name=merge_sirajfull
#SBATCH --partition=PARTITION
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail

ROOT=${PROJECT_ROOT}
ZS_SCRIPTS="${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/zero_shot/s2f_enformer_borzoi_alphagenome/scripts"
PY=${CONDA_ENVS}/analysis/bin/python

mkdir -p "${ROOT}/siraj_full_predictions_merged" "${ROOT}/logs"

"${PY}" "${ZS_SCRIPTS}/merge_prediction_shards_streaming.py" \
  --indir "${ROOT}/siraj_full_predictions/enformer" \
  --outdir "${ROOT}/siraj_full_predictions_merged/enformer" \
  --model_name enformer

"${PY}" "${ZS_SCRIPTS}/merge_prediction_shards_streaming.py" \
  --indir "${ROOT}/siraj_full_predictions/borzoi" \
  --outdir "${ROOT}/siraj_full_predictions_merged/borzoi" \
  --model_name borzoi

"${PY}" "${ZS_SCRIPTS}/merge_prediction_shards_streaming.py" \
  --indir "${ROOT}/siraj_full_predictions/alphagenome_pt_16kb" \
  --outdir "${ROOT}/siraj_full_predictions_merged/alphagenome_pt_16kb" \
  --model_name alphagenome
