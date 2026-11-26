#!/bin/bash
# Zero-shot NT scoring, sharded over a Slurm array. Usage:
#   MODE=single INPUT=variants.tsv OUTDIR=out/nt_siraj sbatch --array=0-47 run_score_nt.sbatch
#   MODE=pair   INPUT=pairs.tsv    OUTDIR=out/nt_siraj_pairs sbatch --array=0-15 run_score_nt.sbatch
# Submit from this directory (or set CODE_DIR). Required env: CONDA_ENVS (conda envs root), REF_DIR (GRCh38 FASTA dir).
# Optional: NT_CHECKPOINT (local HF snapshot dir; default downloads the pinned revision).
#SBATCH --job-name=nt_zero_shot
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/nt_%A_%a.out
#SBATCH --error=logs/nt_%A_%a.err
set -euo pipefail
N_SHARDS=$(( ${SLURM_ARRAY_TASK_MAX:-0} + 1 ))
SHARD=${SLURM_ARRAY_TASK_ID:-0}
mkdir -p "${OUTDIR}"
"${CONDA_ENVS}/nt_v2/bin/python" "${CODE_DIR:-$SLURM_SUBMIT_DIR}/score_nt.py" \
  --mode "${MODE}" --input "${INPUT}" --fasta "${REF_DIR}/hg38.p14.fa" \
  ${NT_CHECKPOINT:+--checkpoint "${NT_CHECKPOINT}"} \
  --precision bf16 --shard-index "${SHARD}" --n-shards "${N_SHARDS}" \
  --out "${OUTDIR}/nt_${MODE}_shard$(printf %03d "${SHARD}").tsv"
