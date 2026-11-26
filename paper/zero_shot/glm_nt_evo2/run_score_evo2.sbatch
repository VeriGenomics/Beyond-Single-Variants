#!/bin/bash
# Zero-shot Evo 2 scoring, sharded over a Slurm array. Usage:
#   MODE=single INPUT=variants.tsv OUTDIR=out/evo2_siraj sbatch --array=0-47 run_score_evo2.sbatch
#   MODE=pair   INPUT=pairs.tsv    OUTDIR=out/evo2_siraj_pairs sbatch --array=0-15 run_score_evo2.sbatch
# Submit from this directory (or set CODE_DIR). Required env: CONDA_ENVS (conda envs root), REF_DIR (GRCh38 FASTA dir).
# Optional: EVO2_CHECKPOINT (local evo2_7b.pt; default lets the evo2 package download it).
#SBATCH --job-name=evo2_zero_shot
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/evo2_%A_%a.out
#SBATCH --error=logs/evo2_%A_%a.err
set -euo pipefail
N_SHARDS=$(( ${SLURM_ARRAY_TASK_MAX:-0} + 1 ))
SHARD=${SLURM_ARRAY_TASK_ID:-0}
mkdir -p "${OUTDIR}"
"${CONDA_ENVS}/evo2/bin/python" "${CODE_DIR:-$SLURM_SUBMIT_DIR}/score_evo2.py" \
  --mode "${MODE}" --input "${INPUT}" --fasta "${REF_DIR}/hg38.p14.fa" \
  ${EVO2_CHECKPOINT:+--checkpoint "${EVO2_CHECKPOINT}"} \
  --batch-size 4 --shard-index "${SHARD}" --n-shards "${N_SHARDS}" \
  --out "${OUTDIR}/evo2_${MODE}_shard$(printf %03d "${SHARD}").tsv"
