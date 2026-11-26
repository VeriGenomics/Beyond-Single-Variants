#!/usr/bin/env bash
#SBATCH --job-name=sirajfull_enf
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/sirajfull_enformer_%A_%a.out
#SBATCH --error=logs/sirajfull_enformer_%A_%a.err

set -euo pipefail

if [[ -n "${CLUSTER_MODULES:-}" ]]; then module load ${CLUSTER_MODULES}; fi  # optional: your cluster modules

ROOT=${PROJECT_ROOT}
ZS_SCRIPTS="${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/zero_shot/s2f_enformer_borzoi_alphagenome/scripts"
INPUTS=${ROOT}/prediction_inputs_siraj_full
SHARDS=${INPUTS}/shards/enformer_shards.tsv
OUTDIR=${ROOT}/siraj_full_predictions/enformer
PY=${CONDA_ENVS}/borzoi_pt/bin/python
TARGETS_TSV=${ROOT}/enformer_targets_human.tsv

mkdir -p "${ROOT}/logs" "${OUTDIR}"
unset PYTHONPATH
export PYTHONPATH="${EXTERNAL_DIR}/enformer-pytorch:${PYTHONPATH:-}"

TASK_OFFSET="${TASK_OFFSET:-0}"
TASK_ID=$((SLURM_ARRAY_TASK_ID + TASK_OFFSET))
LINE_NO=$((TASK_ID + 2))
read -r GLOBAL_SHARD MODEL_NAME SOURCE_TABLE CELL_TYPE SHARD_INDEX NUM_SHARDS START_ROW END_ROW N_VARIANTS < <(
  awk -F '\t' -v line="${LINE_NO}" 'NR==line {print $1, $2, $3, $4, $5, $6, $7, $8, $9}' "${SHARDS}"
)

echo "started=$(date)"
echo "node=$(hostname)"
echo "global_shard=${GLOBAL_SHARD}"
echo "task_id=${TASK_ID} task_offset=${TASK_OFFSET}"
echo "source_table=${SOURCE_TABLE} cell_type=${CELL_TYPE} shard_index=${SHARD_INDEX}/${NUM_SHARDS}"
echo "n_variants=${N_VARIANTS} row_range=${START_ROW}-${END_ROW}"
echo "outdir=${OUTDIR}"
nvidia-smi || true

"${PY}" "${ZS_SCRIPTS}/run_enformer_variant_predictions.py" \
  --manifest_tsv "${INPUTS}/variant_manifest.tsv" \
  --source_table "${SOURCE_TABLE}" \
  --cell_type "${CELL_TYPE}" \
  --shard_index "${SHARD_INDEX}" \
  --num_shards "${NUM_SHARDS}" \
  --targets_tsv "${TARGETS_TSV}" \
  --outdir "${OUTDIR}"

echo "finished=$(date)"
