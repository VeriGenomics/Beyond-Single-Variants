#!/bin/bash
#SBATCH --job-name=evo2_500
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/evo2_full_%A_%a.out
#SBATCH --error=logs/evo2_full_%A_%a.err

set -euo pipefail
unset PYTHONPATH

ROOT=${PERSONAL_GENOME_ROOT}
MANIFEST="$ROOT/manifests/evo2_task_manifest.tsv"
PY=${CONDA_ENVS}/evo2/bin/python
export HF_HOME=${HF_HOME}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TASK_ID="${SLURM_ARRAY_TASK_ID:?array index required}"
LINE_NO=$((TASK_ID + 2))
read -r MODEL SHARD_IDX GENE_IDS_FILE N_GENES TOTAL_PASSES EST_HOURS < <(
  awk -F '\t' -v line="${LINE_NO}" 'NR==line {print $1, $2, $3, $4, $5, $6}' "$MANIFEST"
)
if [[ -z "$MODEL" ]]; then
  echo "No manifest row for array task ${TASK_ID} (line ${LINE_NO}) in ${MANIFEST}" >&2
  exit 1
fi

echo "task_id=$TASK_ID shard=$SHARD_IDX n_genes=$N_GENES total_passes=$TOTAL_PASSES est_hours=$EST_HOURS"
nvidia-smi
cd "$ROOT"
"$PY" scripts/pilot/run_pilot_model.py \
  --model evo2 \
  --pilot-genes-tsv "$ROOT/manifests/combined_500_genes.tsv" \
  --shard-index "$SHARD_IDX" \
  --gene-ids-file "$GENE_IDS_FILE" \
  --out-dir "$ROOT/pilot_results/raw_evo2"
