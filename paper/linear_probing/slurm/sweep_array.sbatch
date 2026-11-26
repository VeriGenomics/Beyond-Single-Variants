#!/bin/bash
#SBATCH --job-name=pb_sweep
#SBATCH --account=ACCOUNT
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/sweep_%x_%A_%a.out
#SBATCH --error=logs/sweep_%x_%A_%a.err
set -uo pipefail
ROOT=${PROBING_ROOT:?set PROBING_ROOT to a working copy of paper/linear_probing}
ENVS=${ENVS:?set ENVS to the root of the conda environments}
export TMPDIR="${ROOT}/tmp/sweep_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export XDG_CACHE_HOME="${TMPDIR}/xdg" PYTHONDONTWRITEBYTECODE=1
# one BLAS thread per process would waste the allocation; cap it at the cpus we asked for
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
trap 'rm -rf "$TMPDIR"' EXIT
# LAYERS as $1 (sbatch --export splits on commas -- the bug that silently ran a 1-layer sweep)
LAYER=$(echo "$1" | cut -d, -f$((SLURM_ARRAY_TASK_ID + 1)))
echo "task ${SLURM_ARRAY_TASK_ID}: $MODEL/$DATASET layer=$LAYER on $(hostname)"
# Interpreter: PROBING_PYTHON if set, else ${ENVS}/nt.
PY="${PROBING_PYTHON:-${ENVS}/nt/bin/python}"
"$PY" -c "import sklearn" || { echo "FATAL: no usable interpreter ($PY)" >&2; exit 3; }
"$PY" "${ROOT}/scripts/run_layer_sweep.py" \
    --models "$MODEL" --datasets "$DATASET" --layers "$LAYER"
