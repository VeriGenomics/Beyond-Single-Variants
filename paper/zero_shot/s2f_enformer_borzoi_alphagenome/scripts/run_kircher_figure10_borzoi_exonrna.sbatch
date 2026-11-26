#!/bin/bash
#SBATCH --job-name=kircher_borzoi_rna
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/kircher_borzoi_exonrna_%A_%a.out
#SBATCH --error=logs/kircher_borzoi_exonrna_%A_%a.err

set -euo pipefail

ROOT="${PROJECT_ROOT}"
ZS_SCRIPTS="${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/zero_shot/s2f_enformer_borzoi_alphagenome/scripts"
ENV_PY="${CONDA_ENVS}/borzoi_pt/bin/python"
SHARDS="${ROOT}/kircher_figure10_inputs/shards/borzoi_shards.tsv"
TASK_ID="${SLURM_ARRAY_TASK_ID}"
MODEL="${BORZOI_MODEL:-johahi/borzoi-replicate-0}"
MODEL_TAG="${MODEL_TAG:-rep0}"
OUTDIR="${ROOT}/kircher_figure10_predictions/borzoi_${MODEL_TAG}_exonrna"

mkdir -p "${ROOT}/logs" "${OUTDIR}"

if [[ -n "${CLUSTER_MODULES:-}" ]]; then module load ${CLUSTER_MODULES}; fi  # optional: your cluster modules

unset PYTHONPATH

LINE_NO=$((TASK_ID + 2))
read -r GLOBAL_SHARD MODEL_NAME SOURCE_TABLE CELL_TYPE SHARD_INDEX NUM_SHARDS START_ROW END_ROW N_VARIANTS < <(
  awk -F '\t' -v line="${LINE_NO}" 'NR==line {print $1, $2, $3, $4, $5, $6, $7, $8, $9}' "${SHARDS}"
)

echo "job_start=$(date)"
echo "global_shard=${GLOBAL_SHARD}"
echo "source_table=${SOURCE_TABLE} cell_type=${CELL_TYPE} shard_index=${SHARD_INDEX}/${NUM_SHARDS}"
echo "borzoi_model=${MODEL}"
echo "outdir=${OUTDIR}"

"${ENV_PY}" "${ZS_SCRIPTS}/run_borzoi_variant_predictions_exonrna.py" \
  --manifest_tsv "${ROOT}/kircher_figure10_inputs/variant_manifest.tsv" \
  --exons_bed "${ROOT}/kircher_figure10_inputs/target_gene_exons.gencodev39.GRCh38.bed" \
  --source_table "${SOURCE_TABLE}" \
  --cell_type "${CELL_TYPE}" \
  --shard_index "${SHARD_INDEX}" \
  --num_shards "${NUM_SHARDS}" \
  --outdir "${OUTDIR}" \
  --targets_txt "${ROOT}/borzoi_targets_human.txt" \
  --model "${MODEL}" \
  --amp

echo "job_end=$(date)"
