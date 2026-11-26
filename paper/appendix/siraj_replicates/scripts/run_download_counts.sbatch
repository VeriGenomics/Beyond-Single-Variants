#!/usr/bin/env bash
# Stream ENCODE MPRAcount matrices (Siraj haplotype libraries) and aggregate barcodes -> oligos.
#   sbatch --array=1-35%6 scripts/run_download_counts.sbatch
# Row i (1-based, excluding header) of inputs/encode_count_matrix_manifest.tsv.
#SBATCH --job-name=siraj_counts
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
NC=${PREDICTION_TABLES}/siraj_replicates
PY=${CONDA_ENVS}/analysis/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/siraj_replicates/encode_count_matrix_manifest.tsv")
LIB=$(cut -f1 <<<"${LINE}"); CT=$(cut -f2 <<<"${LINE}"); ACC=$(cut -f3 <<<"${LINE}")
OUT="${NC}/inputs/encode_oligo_counts/${LIB}_${CT}_${ACC}.oligo_counts.tsv.gz"
echo "start=$(date) node=$(hostname) lib=${LIB} ct=${CT} acc=${ACC}"
if [[ -s "${OUT}" ]]; then echo "exists, skipping"; exit 0; fi
URL="https://www.encodeproject.org/files/${ACC}/@@download/${ACC}.tsv"
curl -sSfL --retry 5 --retry-delay 20 "${URL}" | "${PY}" -I "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/siraj_replicates/scripts/10_aggregate_encode_counts.py" --out "${OUT}.tmp"
mv "${OUT}.tmp" "${OUT}"
echo "end=$(date)"
