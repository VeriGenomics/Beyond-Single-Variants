#!/bin/bash
#SBATCH --job-name=kircher_alphagenome
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/kircher_alpha_pt_%A_%a.out
#SBATCH --error=logs/kircher_alpha_pt_%A_%a.err

set -euo pipefail

echo "AlphaGenome Kircher job started at $(date)"
echo "node=$(hostname)"

if [[ "${LOAD_CLUSTER_MODULES:-0}" == "1" ]]; then
  if [[ -n "${CLUSTER_MODULES:-}" ]]; then module load ${CLUSTER_MODULES}; fi  # optional: your cluster modules
fi

PY="${CONDA_ENVS}/borzoi_pt/bin/python"
ROOT="${PROJECT_ROOT}"
ZS_SCRIPTS="${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/zero_shot/s2f_enformer_borzoi_alphagenome/scripts"
INPUTS="${ROOT}/kircher_figure10_inputs"
SHARDS="${ALPHAGENOME_PT_SHARDS:-${INPUTS}/shards/alphagenome_pt_shards.tsv}"
OUTDIR="${ALPHAGENOME_PT_OUTDIR:-${ROOT}/kircher_figure10_predictions/alphagenome_pt_papermap}"
TARGET_MAPPING="${INPUTS}/alphagenome_target_mapping.tsv"
INTERVAL_WIDTH="${INTERVAL_WIDTH:-100kb}"
DTYPE_POLICY="${DTYPE_POLICY:-full}"

mkdir -p "${ROOT}/logs" "${OUTDIR}"

unset PYTHONPATH
export PYTHONPATH="${EXTERNAL_DIR}/alphagenome-pytorch/src:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export ALPHAGENOME_PT_WEIGHTS="${ALPHAGENOME_PT_WEIGHTS:-${EXTERNAL_DIR}/alphagenome-pytorch/weights/model_all_folds.safetensors}"

TASK_ID="${SLURM_ARRAY_TASK_ID:?need array id}"
LINE_NO=$((TASK_ID + 2))
read -r GLOBAL_SHARD MODEL_NAME SOURCE_TABLE CELL_TYPE SHARD_INDEX NUM_SHARDS START_ROW END_ROW N_VARIANTS < <(
  awk -F '\t' -v line="${LINE_NO}" 'NR==line {print $1, $2, $3, $4, $5, $6, $7, $8, $9}' "${SHARDS}"
)

echo "global_shard=${GLOBAL_SHARD}"
echo "source_table=${SOURCE_TABLE} cell_type=${CELL_TYPE} shard_index=${SHARD_INDEX}/${NUM_SHARDS}"
echo "n_variants=${N_VARIANTS} row_range=${START_ROW}-${END_ROW}"
echo "weights=${ALPHAGENOME_PT_WEIGHTS}"
echo "outdir=${OUTDIR}"
echo "target_mapping=${TARGET_MAPPING}"
echo "interval_width=${INTERVAL_WIDTH}"
echo "dtype_policy=${DTYPE_POLICY}"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
fi

"${PY}" "${ZS_SCRIPTS}/run_alphagenome_pt_variant_predictions.py" \
  --manifest_tsv "${INPUTS}/variant_manifest.tsv" \
  --source_table "${SOURCE_TABLE}" \
  --cell_type "${CELL_TYPE}" \
  --shard_index "${SHARD_INDEX}" \
  --num_shards "${NUM_SHARDS}" \
  --outdir "${OUTDIR}" \
  --weights "${ALPHAGENOME_PT_WEIGHTS}" \
  --target_mapping_tsv "${TARGET_MAPPING}" \
  --interval_width "${INTERVAL_WIDTH}" \
  --dtype_policy "${DTYPE_POLICY}"

echo "AlphaGenome Kircher job finished at $(date)"
