#!/usr/bin/env bash
# SCRIPT=01_build_tables.py [ARGS="..."] sbatch [--cpus-per-task=N --mem=XG --time=HH:MM:SS] scripts/run_cpu.sbatch
#SBATCH --job-name=gnl
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
D=${PREDICTION_TABLES}/global_nonlinearity
PY=${CONDA_ENVS}/analysis/bin/python
N=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N TORCH_NUM_THREADS=$N
echo "start=$(date) node=$(hostname) script=${SCRIPT} args=${ARGS:-} task=${SLURM_ARRAY_TASK_ID:-none}"
mkdir -p "${D}"; cd "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/global_nonlinearity/scripts"
ARGS="${ARGS:-}"
ARGS="${ARGS//@TASK@/${SLURM_ARRAY_TASK_ID:-0}}"
"${PY}" "${SCRIPT}" ${ARGS}
echo "end=$(date)"
