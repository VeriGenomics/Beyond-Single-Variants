#!/bin/bash
#SBATCH --job-name=extract_pairs
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=logs/extract_pairs_%x_%j.out
#SBATCH --error=logs/extract_pairs_%x_%j.err
#
# Pair (four-haplotype) extraction -- Task 2, single-to-pair transfer (see extract_pairs_*.py
# docstrings).
# One sbatch submission per (model, dataset): MODEL=alphagenome|enformer|borzoi, DATASET=siraj|abell.

set -euo pipefail
PKG_ROOT=${PROBING_ROOT:?set PROBING_ROOT to the linear-probing working directory (labels/, splits/, embeddings, outputs)}
PROD="${PKG_ROOT}/production"
export HF_HOME="${HF_HOME:-${HF_HOME}}"
export PYTHONUNBUFFERED=1

: "${MODEL:?Set MODEL=alphagenome|enformer|borzoi}"
: "${DATASET:?Set DATASET=siraj|abell}"
: "${BATCH_SIZE:?Set BATCH_SIZE (e.g. 2 alphagenome, 4 enformer/borzoi)}"
: "${PROBE_ENV:?Set PROBE_ENV=/path/to/model-env/bin/python3}"

echo "[$(date -Iseconds)] host=$(hostname) job=${SLURM_JOB_ID} model=${MODEL} dataset=${DATASET} batch_size=${BATCH_SIZE}"
"$PROBE_ENV" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "[$(date -Iseconds)] === provenance check ==="
"$PROBE_ENV" "${PROD}/verify_canonical_provenance.py"

echo "[$(date -Iseconds)] === pair extraction ==="
"$PROBE_ENV" "${PROD}/extract_pairs_${MODEL}.py" --dataset "${DATASET}" --batch-size "${BATCH_SIZE}"

echo "[$(date -Iseconds)] done -- pair_metadata.tsv.gz in embeddings/${MODEL}/${DATASET}/"
