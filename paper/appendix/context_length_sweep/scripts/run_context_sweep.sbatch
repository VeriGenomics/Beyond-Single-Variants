#!/usr/bin/env bash
# AlphaGenome context-length sweep for the pair-haplotype (regulatory-epistasis) benchmark.
# Identical to scripts/run_{abell,siraj}_pair_haplotype_full.sbatch except:
#   * --alphagenome_interval_width is set from $WIDTH (16kb|100kb|300kb|500kb|1mb = 2^14..2^20 bp)
#   * outputs go to this sweep folder
#   * --alphagenome_batch_size (haplotypes per forward pass; 4 = original)
#   * --save_all_tracks: extra per-shard .npz with all 4,992 non-splice tracks (benchmark outputs unchanged)
#   * PYTHONPATH / weights / tracks-json are read from $EXTERNAL_DIR (see envs/README.md)
#
# Required env: DATASET (abell|siraj), WIDTH. Optional: NUM_SHARDS, BATCH, MANIFEST, OUTDIR, TAG.
#SBATCH --job-name=ag_ctx
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

if [[ -n "${CLUSTER_MODULES:-}" ]]; then module load ${CLUSTER_MODULES}; fi  # optional: your cluster modules

ROOT=${PROJECT_ROOT}
SWEEP=${PREDICTION_TABLES}/context_length_sweep
MODEL_RUNS=${EXTERNAL_DIR}
PY=${CONDA_ENVS}/borzoi_pt/bin/python

DATASET="${DATASET:?set DATASET to abell or siraj}"
WIDTH="${WIDTH:?set WIDTH to 16kb, 100kb, 300kb, 500kb or 1mb}"
BATCH="${BATCH:-4}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
TAG="${TAG:-full}"
if [[ "${DATASET}" == "abell" ]]; then
  NUM_SHARDS="${NUM_SHARDS:-10}"
  MAPPING_ARGS=(--target_mapping_source_table abell)   # as in run_abell_pair_haplotype_full.sbatch
else
  NUM_SHARDS="${NUM_SHARDS:-44}"
  MAPPING_ARGS=()                                      # siraj = script default, as in run_siraj_pair_haplotype_full.sbatch
fi
MANIFEST="${MANIFEST:-${ROOT}/${DATASET}_pair_haplotype_predictions/inputs/${DATASET}_pair_haplotype_manifest.full.tsv}"
OUTDIR="${OUTDIR:-${SWEEP}/predictions/${DATASET}/${WIDTH}}"

mkdir -p "${OUTDIR}"
unset PYTHONPATH
export PYTHONPATH="${MODEL_RUNS}/enformer-pytorch:${MODEL_RUNS}/alphagenome-pytorch/src"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export ALPHAGENOME_PT_WEIGHTS="${MODEL_RUNS}/alphagenome-pytorch/weights/model_all_folds.safetensors"

echo "started=$(date)"
echo "node=$(hostname)"
echo "dataset=${DATASET} width=${WIDTH} batch=${BATCH} tag=${TAG}"
echo "task_id=${TASK_ID} num_shards=${NUM_SHARDS} manifest=${MANIFEST} outdir=${OUTDIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

"${PY}" "${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/appendix/context_length_sweep/scripts/run_pair_haplotype_alphagenome_context.py" \
  --model alphagenome_pt \
  --manifest "${MANIFEST}" \
  --outdir "${OUTDIR}" \
  --tag "${TAG}" \
  --shard_index "${TASK_ID}" \
  --num_shards "${NUM_SHARDS}" \
  "${MAPPING_ARGS[@]}" \
  --alphagenome_tracks_json "${MODEL_RUNS}/chorus/chorus/oracles/alphagenome_source/alphagenome_tracks.json" \
  --alphagenome_interval_width "${WIDTH}" \
  --alphagenome_resolution 128 \
  --alphagenome_dtype_policy full \
  --alphagenome_batch_size "${BATCH}" \
  --save_all_tracks

echo "finished=$(date)"
