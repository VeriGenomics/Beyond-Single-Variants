#!/usr/bin/env bash
# CPU job: merge (optional) + evaluate the AlphaGenome context sweep.
#   sbatch run_evaluate.sbatch                       -> evaluate all widths that have merged outputs
#   MERGE="16kb 1mb" sbatch run_evaluate.sbatch      -> merge those widths (both datasets) first
#   EVAL_ARGS="--widths none" sbatch ...             -> only check that paper_16kb reproduces Table 1
#SBATCH --job-name=ag_ctx_eval
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
SWEEP=${PREDICTION_TABLES}/context_length_sweep
PY=${CONDA_ENVS}/analysis/bin/python   # same env as paper/analysis
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

echo "started=$(date) node=$(hostname)"
for W in ${MERGE:-}; do
  for D in abell siraj; do
    "${PY}" "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/context_length_sweep/scripts/merge_context_sweep.py" --dataset "${D}" --width "${W}"
  done
done
# shellcheck disable=SC2086
"${PY}" "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/context_length_sweep/scripts/evaluate_context_sweep.py" ${EVAL_ARGS:-}
"${PY}" "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/context_length_sweep/scripts/plot_context_sweep.py"
echo "finished=$(date)"
