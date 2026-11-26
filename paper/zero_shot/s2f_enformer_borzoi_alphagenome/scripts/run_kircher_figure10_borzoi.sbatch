#!/bin/bash
#SBATCH --job-name=kircher_borzoi
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/kircher_borzoi_%A_%a.out
#SBATCH --error=logs/kircher_borzoi_%A_%a.err

set -euo pipefail

if [[ -n "${CLUSTER_MODULES:-}" ]]; then module load ${CLUSTER_MODULES}; fi  # optional: your cluster modules

unset PYTHONPATH
PY="${CONDA_ENVS}/borzoi_pt/bin/python"
ROOT="${PROJECT_ROOT}"
ZS_SCRIPTS="${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/zero_shot/s2f_enformer_borzoi_alphagenome/scripts"
INPUTS="${ROOT}/kircher_figure10_inputs"
SHARDS="${INPUTS}/shards/borzoi_shards.tsv"
TARGETS_TXT="${ROOT}/borzoi_targets_human.txt"
BORZOI_MODEL="${BORZOI_MODEL:-johahi/borzoi-replicate-0}"
MODEL_TAG="${MODEL_TAG:-rep0}"
OUTDIR="${ROOT}/kircher_figure10_predictions/borzoi_${MODEL_TAG}"

mkdir -p "${ROOT}/logs" "${OUTDIR}"

TASK_ID="${SLURM_ARRAY_TASK_ID:?need array id}"
LINE_NO=$((TASK_ID + 2))
read -r GLOBAL_SHARD MODEL_NAME SOURCE_TABLE CELL_TYPE SHARD_INDEX NUM_SHARDS START_ROW END_ROW N_VARIANTS < <(
  awk -F '\t' -v line="${LINE_NO}" 'NR==line {print $1, $2, $3, $4, $5, $6, $7, $8, $9}' "${SHARDS}"
)

echo "job_start=$(date)"
echo "global_shard=${GLOBAL_SHARD}"
echo "source_table=${SOURCE_TABLE} cell_type=${CELL_TYPE} shard_index=${SHARD_INDEX}/${NUM_SHARDS}"
echo "borzoi_model=${BORZOI_MODEL}"
echo "outdir=${OUTDIR}"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
fi

"${PY}" "${ZS_SCRIPTS}/run_borzoi_variant_predictions.py" \
  --manifest_tsv "${INPUTS}/variant_manifest.tsv" \
  --source_table "${SOURCE_TABLE}" \
  --cell_type "${CELL_TYPE}" \
  --shard_index "${SHARD_INDEX}" \
  --num_shards "${NUM_SHARDS}" \
  --outdir "${OUTDIR}" \
  --targets_txt "${TARGETS_TXT}" \
  --model "${BORZOI_MODEL}" \
  --bin_radius 62 \
  --amp

echo "job_end=$(date)"
