#!/bin/bash
#SBATCH --job-name=pair_sup_probe
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Run Appendix C.3 (Table C3) pair-supervised probes for one (DATASET, MODEL) pair.
# Required environment variables:
#   PAPER_DIR      path to this repository's paper/ folder
#   PROBING_ROOT   linear-probing working directory containing labels/, splits/, embeddings/
#   CONDA_ENVS     root of conda environments ($CONDA_ENVS/probing_bench/bin/python)
#   DATASET        siraj | abell
#   MODEL          enformer | borzoi | alphagenome | nt | evo2
# Optional:
#   LAYER          gLM layer (NT: layer_15 for siraj, layer_7 for abell; Evo 2: blocks.4)
#   OUT_DIR        output directory (default: $PREDICTION_TABLES/pair_supervised_probes)
#   EMBEDDING_DIR  explicit embedding directory override

set -euo pipefail
mkdir -p logs

PY="${CONDA_ENVS}/probing_bench/bin/python"
SCRIPT="${PAPER_DIR}/appendix/pair_supervised_probes/run_pair_supervised_probe.py"
OUT="${OUT_DIR:-${PREDICTION_TABLES}/pair_supervised_probes}"

# 1 BLAS thread per worker while ThreadPoolExecutor parallelizes the 13x5 inner-CV Cholesky solves
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

EXTRA_ARGS=()
if [[ -n "${LAYER:-}" ]]; then
  EXTRA_ARGS+=(--layer "${LAYER}")
fi
if [[ -n "${EMBEDDING_DIR:-}" ]]; then
  EXTRA_ARGS+=(--embedding-dir "${EMBEDDING_DIR}")
fi

"${PY}" "${SCRIPT}" \
  --dataset "${DATASET}" \
  --model "${MODEL}" \
  --probing-root "${PROBING_ROOT}" \
  --out-dir "${OUT}" \
  --workers "${SLURM_CPUS_PER_TASK:-16}" \
  "${EXTRA_ARGS[@]}"
