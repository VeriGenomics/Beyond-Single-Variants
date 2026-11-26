#!/usr/bin/env bash
# Generic CPU job:  SCRIPT=01_extract_pair_scores.py [ARGS="..."] sbatch scripts/run_cpu.sbatch
#SBATCH --job-name=t3_labels
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
D=${PREDICTION_TABLES}/t3_labels_alt_metrics
PY=${CONDA_ENVS}/analysis/bin/python   # same env as paper/analysis
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "start=$(date) node=$(hostname) script=${SCRIPT} args=${ARGS:-}"
mkdir -p "${D}" && cd "${D}"
# shellcheck disable=SC2086
"${PY}" "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/t3_labels_alt_metrics/scripts/${SCRIPT}" ${ARGS:-}
echo "end=$(date)"
