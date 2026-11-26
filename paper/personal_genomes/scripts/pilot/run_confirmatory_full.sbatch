#!/bin/bash
#SBATCH --job-name=confirm_400
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/confirm_%A_%a.out
#SBATCH --error=logs/confirm_%A_%a.err

set -euo pipefail

ROOT=${PERSONAL_GENOME_ROOT}
MANIFEST="$ROOT/manifests/confirmatory_task_manifest.tsv"

TASK_ID="${SLURM_ARRAY_TASK_ID:?array index required}"
LINE_NO=$((TASK_ID + 2))
read -r MODEL SHARD_IDX GENE_IDS_FILE N_GENES TOTAL_PASSES EST_HOURS < <(
  awk -F '\t' -v line="${LINE_NO}" 'NR==line {print $1, $2, $3, $4, $5, $6}' "$MANIFEST"
)

if [[ -z "$MODEL" ]]; then
  echo "No manifest row for array task ${TASK_ID} (line ${LINE_NO}) in ${MANIFEST}" >&2
  exit 1
fi

unset PYTHONPATH

if [[ "$MODEL" == "enformer" ]]; then
  # Same environment/fix as the 100-gene pilot: official TF-Hub checkpoint,
  # chorus-enformer env, no gcc module (breaks this env's pandas), explicit
  # CUDA lib path (TF otherwise silently falls back to CPU).
  ENV_DIR=${CONDA_ENVS}/chorus-enformer
  PY="$ENV_DIR/bin/python"
  NVIDIA_LIBS=$(find "$ENV_DIR/lib/python3.10/site-packages/nvidia" -maxdepth 2 -type d -name lib 2>/dev/null | tr '\n' ':')
  export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:-}"
  export TFHUB_CACHE_DIR="$ROOT/metadata/tfhub_cache"
else
  if [[ -n "${CLUSTER_MODULES:-}" ]]; then module load ${CLUSTER_MODULES}; fi  # optional: your cluster modules
  PY=${CONDA_ENVS}/borzoi_pt/bin/python
  if [[ "$MODEL" == "alphagenome" ]]; then
    export PYTHONPATH=${EXTERNAL_DIR}/alphagenome-pytorch/src
  fi
fi
export HF_HUB_OFFLINE=1

echo "task_id=$TASK_ID model=$MODEL shard=$SHARD_IDX n_genes=$N_GENES total_passes=$TOTAL_PASSES est_hours=$EST_HOURS"
echo "gene_ids_file=$GENE_IDS_FILE"
nvidia-smi
cd "$ROOT"
"$PY" scripts/pilot/run_pilot_model.py \
  --model "$MODEL" \
  --pilot-genes-tsv "$ROOT/manifests/genes.tsv" \
  --shard-index "$SHARD_IDX" \
  --gene-ids-file "$GENE_IDS_FILE" \
  --out-dir "$ROOT/pilot_results/raw_confirmatory"
