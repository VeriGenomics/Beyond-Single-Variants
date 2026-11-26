#!/usr/bin/env bash
# task -> (k, seed): k=0 seeds 0-3, k=0.5/1/2 seeds 0-1; 100 replicates each
KS=(0 0 0 0 0.5 0.5 1 1 2 2); SS=(0 1 2 3 0 1 0 1 0 1)
i=${SLURM_ARRAY_TASK_ID}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/global_nonlinearity/protocol_v2"
${CONDA_ENVS}/analysis/bin/python power_check.py --k ${KS[$i]} --nrep 100 --seed ${SS[$i]} ${EXTRA:-}
