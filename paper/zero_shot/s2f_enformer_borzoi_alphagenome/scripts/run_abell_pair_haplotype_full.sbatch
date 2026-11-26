#!/usr/bin/env bash
#SBATCH --job-name=abell_pairhap_full
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/abell_pairhap_full_%x_%A_%a.out
#SBATCH --error=logs/abell_pairhap_full_%x_%A_%a.err

set -euo pipefail

if [[ -n "${CLUSTER_MODULES:-}" ]]; then module load ${CLUSTER_MODULES}; fi  # optional: your cluster modules

ROOT=${PROJECT_ROOT}
ZS_SCRIPTS="${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/zero_shot/s2f_enformer_borzoi_alphagenome/scripts"
PY=${CONDA_ENVS}/borzoi_pt/bin/python
MODEL="${MODEL:?set MODEL to enformer, borzoi, or alphagenome_pt}"
NUM_SHARDS="${NUM_SHARDS:-10}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?need array id}"

mkdir -p "${ROOT}/logs" "${ROOT}/abell_pair_haplotype_predictions/model_full"
unset PYTHONPATH
export PYTHONPATH="${EXTERNAL_DIR}/enformer-pytorch:${EXTERNAL_DIR}/alphagenome-pytorch/src:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export ALPHAGENOME_PT_WEIGHTS="${ALPHAGENOME_PT_WEIGHTS:-${EXTERNAL_DIR}/alphagenome-pytorch/weights/model_all_folds.safetensors}"

echo "started=$(date)"
echo "node=$(hostname)"
echo "model=${MODEL}"
echo "task_id=${TASK_ID} num_shards=${NUM_SHARDS}"
nvidia-smi || true

EXTRA=()
if [[ "${MODEL}" == "borzoi" ]]; then
  EXTRA+=(--amp)
fi

"${PY}" "${ZS_SCRIPTS}/run_siraj_pair_haplotype_model_predictions.py" \
  --model "${MODEL}" \
  --manifest "${ROOT}/abell_pair_haplotype_predictions/inputs/abell_pair_haplotype_manifest.full.tsv" \
  --outdir "${ROOT}/abell_pair_haplotype_predictions/model_full" \
  --tag full \
  --shard_index "${TASK_ID}" \
  --num_shards "${NUM_SHARDS}" \
  --target_mapping_source_table abell \
  --alphagenome_interval_width 16kb \
  --alphagenome_resolution 128 \
  --alphagenome_dtype_policy full \
  "${EXTRA[@]}"

echo "finished=$(date)"
