#!/bin/bash
#SBATCH --job-name=merge_validate
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=logs/merge_validate_%x_%j.out
#SBATCH --error=logs/merge_validate_%x_%j.err
#
# CPU-only: merge sharded extraction output into the canonical embedding package, then validate.
# Submit only after ALL array tasks for (MODEL, DATASET, NUM_SHARDS) have completed successfully.

set -euo pipefail
PKG_ROOT=${PROBING_ROOT:?set PROBING_ROOT to the linear-probing working directory (labels/, splits/, embeddings, outputs)}
PROD="${PKG_ROOT}/production"
STATS_ENV=${CONDA_ENVS}/probing_bench/bin/python3
export PYTHONUNBUFFERED=1

: "${MODEL:?Set MODEL=alphagenome|enformer|borzoi}"
: "${DATASET:?Set DATASET=siraj|abell|kircher}"
: "${NUM_SHARDS:?Set NUM_SHARDS}"

echo "[$(date -Iseconds)] host=$(hostname) job=${SLURM_JOB_ID} model=${MODEL} dataset=${DATASET} num_shards=${NUM_SHARDS}"

echo "[$(date -Iseconds)] === provenance check ==="
"$STATS_ENV" "${PROD}/verify_canonical_provenance.py"

echo "[$(date -Iseconds)] === merging ${NUM_SHARDS} shards ==="
"$STATS_ENV" "${PROD}/merge_shards.py" --model "${MODEL}" --dataset "${DATASET}" --num-shards "${NUM_SHARDS}"

echo "[$(date -Iseconds)] === provenance re-check before validation ==="
"$STATS_ENV" "${PROD}/verify_canonical_provenance.py"

echo "[$(date -Iseconds)] === validating merged embedding format ==="
"$STATS_ENV" "${PKG_ROOT}/scripts/validate_embedding_format.py" --model "${MODEL}" --dataset "${DATASET}"

echo "[$(date -Iseconds)] done -- run the shared probing command separately once all three models' "
echo "  embeddings for ${DATASET} exist."
