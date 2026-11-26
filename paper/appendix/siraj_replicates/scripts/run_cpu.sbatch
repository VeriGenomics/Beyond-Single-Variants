#!/usr/bin/env bash
# Generic CPU job for this analysis:  SCRIPT=01_extract_t2_units.py [ARGS="..."] sbatch scripts/run_cpu.sbatch
#SBATCH --job-name=siraj_replicates
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
NC=${PREDICTION_TABLES}/siraj_replicates
PY=${CONDA_ENVS}/analysis/bin/python   # same env as paper/analysis
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "start=$(date) node=$(hostname) script=${SCRIPT} args=${ARGS:-}"
mkdir -p "${NC}" && cd "${NC}"
# shellcheck disable=SC2086
"${PY}" "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/siraj_replicates/scripts/${SCRIPT}" ${ARGS:-}
echo "end=$(date)"
