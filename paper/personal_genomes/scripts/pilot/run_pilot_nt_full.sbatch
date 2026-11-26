#!/bin/bash
#SBATCH --job-name=pilot_nt_500
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/nt_full_%A_%a.out
#SBATCH --error=logs/nt_full_%A_%a.err

set -euo pipefail
unset PYTHONPATH

ROOT=${PERSONAL_GENOME_ROOT}
PY=${CONDA_ENVS}/nt_v2/bin/python
export HF_HUB_OFFLINE=1
NUM_SHARDS="${NUM_SHARDS:-14}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?array index required}"

echo "task_id=$TASK_ID num_shards=$NUM_SHARDS"
nvidia-smi
cd "$ROOT"
"$PY" scripts/pilot/run_pilot_nt.py \
  --pilot-genes-tsv "$ROOT/manifests/combined_500_genes.tsv" \
  --shard-index "$TASK_ID" \
  --num-shards "$NUM_SHARDS" \
  --out-dir "$ROOT/pilot_results/raw_nt"
