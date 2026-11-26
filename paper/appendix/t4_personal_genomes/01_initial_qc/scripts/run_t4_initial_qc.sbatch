#!/bin/bash
#SBATCH --job-name=t4_initial_qc
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# T4 initial QC: read-only on all existing results, no model inference.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${CONDA_ENVS}/analysis/bin/python
QC=${PREDICTION_TABLES}/t4_personal_genomes/01_initial_qc

echo "== existing mock-model bookkeeping test (scripts/pilot/test_additive_bookkeeping.py)"
mkdir -p "$QC/results"
$PY "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/personal_genomes/scripts/pilot/test_additive_bookkeeping.py" 2>&1 | tee "$QC/results/test_additive_bookkeeping.log"

echo "== QC"
$PY "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/t4_personal_genomes/01_initial_qc/scripts/t4_initial_qc.py"
