#!/bin/bash
#SBATCH --job-name=personal_genome_counts
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/counts_%A_%a.out
#SBATCH --error=logs/counts_%A_%a.err

set -euo pipefail
ROOT=${PERSONAL_GENOME_ROOT}
PY=${CONDA_ENVS}/genotype_prep/bin/python
MODELS=(alphagenome enformer borzoi)
MODEL=${MODELS[${SLURM_ARRAY_TASK_ID:?array index 0-2 required}]}
export PYTHONPATH="$ROOT/python_packages"

cd "$ROOT"
/usr/bin/time -v "$PY" scripts/count_variant_haplotypes.py --model "$MODEL"
