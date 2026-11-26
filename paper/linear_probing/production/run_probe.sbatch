#!/bin/bash
#SBATCH --job-name=run_probe
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/run_probe_%x_%j.out
#SBATCH --error=logs/run_probe_%x_%j.err
#
# CPU-only: the shared, UNMODIFIED run_linear_probe.py. Submit only after validate_embedding_format.py
# has passed for (MODEL, DATASET).

set -euo pipefail
PKG_ROOT=${PROBING_ROOT:?set PROBING_ROOT to the linear-probing working directory (labels/, splits/, embeddings, outputs)}
PROD="${PKG_ROOT}/production"
STATS_ENV=${CONDA_ENVS}/probing_bench/bin/python3
export PYTHONUNBUFFERED=1

: "${MODEL:?Set MODEL=alphagenome|enformer|borzoi}"
: "${DATASET:?Set DATASET=siraj|abell|kircher}"

echo "[$(date -Iseconds)] host=$(hostname) job=${SLURM_JOB_ID} model=${MODEL} dataset=${DATASET}"

echo "[$(date -Iseconds)] === provenance check ==="
"$STATS_ENV" "${PROD}/verify_canonical_provenance.py"

echo "[$(date -Iseconds)] === run_linear_probe.py (unmodified) ==="
"$STATS_ENV" "${PKG_ROOT}/scripts/run_linear_probe.py" \
    --dataset "${DATASET}" --model "${MODEL}" \
    --embedding-dir "${PKG_ROOT}/embeddings/${MODEL}/${DATASET}" \
    --labels "${PKG_ROOT}/labels/${DATASET}_single_labels.tsv.gz" \
    --split-manifest "${PKG_ROOT}/splits/${DATASET}_probe_folds.tsv" \
    --pooling overlap_weighted_local \
    --output-dir "${PKG_ROOT}/single_variant_results/${MODEL}_${DATASET}"

echo "[$(date -Iseconds)] done -- results in ${PKG_ROOT}/single_variant_results/${MODEL}_${DATASET}"
