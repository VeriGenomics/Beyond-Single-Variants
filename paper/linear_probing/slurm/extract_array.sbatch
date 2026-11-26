#!/bin/bash
#SBATCH --job-name=pb_extract
#SBATCH --account=ACCOUNT
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/extract_%x_%A_%a.out
#SBATCH --error=logs/extract_%x_%A_%a.err
set -uo pipefail
ROOT=${PROBING_ROOT:?set PROBING_ROOT to a working copy of paper/linear_probing}
ENVS=${ENVS:?set ENVS to the root of the conda environments}
# per-task cache dirs: concurrent array tasks must not race on one HF/triton cache
export TMPDIR="${ROOT}/tmp/task_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export HF_HOME="${ROOT}/cache/hf" TORCH_HOME="${ROOT}/cache/torch"
export XDG_CACHE_HOME="${TMPDIR}/xdg" TRITON_CACHE_DIR="${TMPDIR}/triton"
export CUDA_CACHE_PATH="${TMPDIR}/cuda" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
trap 'rm -rf "$TMPDIR"' EXIT
# LAYERS arrives as $1, NOT via --export: sbatch's --export parses commas as variable separators,
# so --export=ALL,LAYERS="layer_1,layer_7,..." silently delivered LAYERS=layer_1 and the array ran
# a one-layer sweep while reporting success.
LAYERS="$1"
if [ -z "$LAYERS" ]; then echo "FATAL: no layers given as \$1"; exit 2; fi
if [ "$MODEL" = "nt" ]; then PY="${ENVS}/nt/bin/python"; else PY="${ENVS}/evo2/bin/python"; fi
echo "task ${SLURM_ARRAY_TASK_ID}/${NTASKS} on $(hostname): $MODEL/$DATASET"
nvidia-smi --query-gpu=name --format=csv,noheader
$PY "${ROOT}/scripts/extract_representations.py" \
    --model "$MODEL" --dataset "$DATASET" --layers "$LAYERS" \
    --shard-size 512 --shard-select "${SLURM_ARRAY_TASK_ID}/${NTASKS}"
