#!/bin/bash
#SBATCH --job-name=probe_extract
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=logs/extract_%x_%j.out
#SBATCH --error=logs/extract_%x_%j.err
#
# Generic production-extraction template -- one sbatch submission per (model, dataset), 9 in total
# (3 models x 3 datasets), parameterized via --export and command-line SBATCH overrides; each sets
# MODEL/DATASET/BATCH_SIZE/PARTITION/MEM/TIME/PROBE_ENV.

set -euo pipefail
PKG_ROOT=${PROBING_ROOT:?set PROBING_ROOT to the linear-probing working directory (labels/, splits/, embeddings, outputs)}
PROD="${PKG_ROOT}/production"
STATS_ENV=${CONDA_ENVS}/probing_bench/bin/python3
export HF_HOME="${HF_HOME:-${HF_HOME}}"
export PYTHONUNBUFFERED=1

: "${MODEL:?Set MODEL=alphagenome|enformer|borzoi}"
: "${DATASET:?Set DATASET=siraj|abell|kircher}"
: "${BATCH_SIZE:?Set BATCH_SIZE=2 (alphagenome) or 4 (enformer/borzoi)}"
: "${PROBE_ENV:?Set PROBE_ENV=/path/to/model-env/bin/python3}"

echo "[$(date -Iseconds)] host=$(hostname) job=${SLURM_JOB_ID} model=${MODEL} dataset=${DATASET} batch_size=${BATCH_SIZE}"
"$PROBE_ENV" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "[$(date -Iseconds)] === provenance check ==="
"$PROBE_ENV" "${PROD}/verify_canonical_provenance.py"

EXTRA_ARGS=()
if [[ "${MODEL}" == "alphagenome" ]]; then
  EXTRA_ARGS+=(--pooling-device gpu)
fi

echo "[$(date -Iseconds)] === extraction ==="
"$PROBE_ENV" "${PROD}/extract_${MODEL}.py" --dataset "${DATASET}" --batch-size "${BATCH_SIZE}" "${EXTRA_ARGS[@]}"

echo "[$(date -Iseconds)] === provenance check (re-verify before the statistical step) ==="
"$PROBE_ENV" "${PROD}/verify_canonical_provenance.py"

echo "[$(date -Iseconds)] === validating embedding format ==="
"$STATS_ENV" "${PKG_ROOT}/scripts/validate_embedding_format.py" --model "${MODEL}" --dataset "${DATASET}"

echo "[$(date -Iseconds)] done -- run_linear_probe.py NOT invoked here; run separately once all"
echo "  three models' embeddings for ${DATASET} exist, to compare them side by side."
