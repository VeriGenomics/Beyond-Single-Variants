#!/bin/bash
#SBATCH --job-name=geuvadis_bgzf
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/index_%A_%a.out
#SBATCH --error=logs/index_%A_%a.err

set -euo pipefail
ROOT=${PERSONAL_GENOME_ROOT}
PY=${CONDA_ENVS}/genotype_prep/bin/python
export PYTHONPATH="$ROOT/python_packages"
cd "$ROOT"
/usr/bin/time -v "$PY" scripts/make_indexed_subset.py --chromosome "${SLURM_ARRAY_TASK_ID:?chromosome array 1-22 required}"
