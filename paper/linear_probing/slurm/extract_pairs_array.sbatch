#!/bin/bash
#SBATCH --job-name=pb_pairs
#SBATCH --account=ACCOUNT
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/pairs_%x_%A_%a.out
#SBATCH --error=logs/pairs_%x_%A_%a.err
set -uo pipefail
ROOT=${PROBING_ROOT:?set PROBING_ROOT to a working copy of paper/linear_probing}
ENVS=${ENVS:?set ENVS to the root of the conda environments}
export TMPDIR="${ROOT}/tmp/pairs_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export HF_HOME="${ROOT}/cache/hf" TORCH_HOME="${ROOT}/cache/torch"
export XDG_CACHE_HOME="${TMPDIR}/xdg" TRITON_CACHE_DIR="${TMPDIR}/triton"
export CUDA_CACHE_PATH="${TMPDIR}/cuda" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
trap 'rm -rf "$TMPDIR"' EXIT
LAYERS="$1"
[ -z "$LAYERS" ] && { echo "FATAL: no layers as \$1"; exit 2; }
if [ "$MODEL" = "nt" ]; then PY="${ENVS}/nt/bin/python"; else PY="${ENVS}/evo2/bin/python"; fi
echo "task ${SLURM_ARRAY_TASK_ID}/${NTASKS}: $MODEL/$DATASET pairs on $(hostname)"
$PY "${ROOT}/scripts/extract_pair_representations.py" \
    --model "$MODEL" --dataset "$DATASET" --layers "$LAYERS" \
    --shard-size 128 --shard-select "${SLURM_ARRAY_TASK_ID}/${NTASKS}"
