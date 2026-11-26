#!/bin/bash
#SBATCH --job-name=probe_extract_shard
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/extract_%x_%A_%a.out
#SBATCH --error=logs/extract_%x_%A_%a.err
#
# ARRAY job -- one task per compute shard. Submit with, e.g.:
#   sbatch --array=0-7%8 --time=10:00:00 --partition=PARTITION \
#     --export=ALL,MODEL=alphagenome,DATASET=siraj,BATCH_SIZE=1,NUM_SHARDS=8,PROBE_ENV=... \
#     run_extract_sharded.sbatch
# SLURM_ARRAY_TASK_ID becomes SHARD_ID. Shards are a COMPUTE partition only -- unrelated to CV
# fold/locus group/cell type (see extract_<model>.py --num-shards / shard_utils.py).

set -euo pipefail
PKG_ROOT=${PROBING_ROOT:?set PROBING_ROOT to the linear-probing working directory (labels/, splits/, embeddings, outputs)}
PROD="${PKG_ROOT}/production"
export HF_HOME="${HF_HOME:-${HF_HOME}}"
export PYTHONUNBUFFERED=1

: "${MODEL:?Set MODEL=alphagenome|enformer|borzoi}"
: "${DATASET:?Set DATASET=siraj|abell|kircher}"
: "${BATCH_SIZE:?Set BATCH_SIZE}"
: "${NUM_SHARDS:?Set NUM_SHARDS}"
: "${PROBE_ENV:?Set PROBE_ENV=/path/to/model-env/bin/python3}"
: "${SLURM_ARRAY_TASK_ID:?this script must be submitted with --array=0-N (SHARD_ID comes from the array index)}"
SHARD_ID="${SLURM_ARRAY_TASK_ID}"

echo "[$(date -Iseconds)] host=$(hostname) array_job=${SLURM_ARRAY_JOB_ID} task=${SLURM_ARRAY_TASK_ID} model=${MODEL} dataset=${DATASET} shard=${SHARD_ID}/${NUM_SHARDS}"

echo "[$(date -Iseconds)] === provenance check ==="
"${PROBE_ENV}" "${PROD}/verify_canonical_provenance.py"

EXTRA_ARGS=()
if [[ "${MODEL}" == "alphagenome" ]]; then
  EXTRA_ARGS+=(--pooling-device gpu)
fi

echo "[$(date -Iseconds)] === extracting shard ${SHARD_ID}/${NUM_SHARDS} ==="
"${PROBE_ENV}" "${PROD}/extract_${MODEL}.py" --dataset "${DATASET}" --batch-size "${BATCH_SIZE}" \
    --num-shards "${NUM_SHARDS}" --shard-id "${SHARD_ID}" "${EXTRA_ARGS[@]}"

echo "[$(date -Iseconds)] shard ${SHARD_ID}/${NUM_SHARDS} done"
