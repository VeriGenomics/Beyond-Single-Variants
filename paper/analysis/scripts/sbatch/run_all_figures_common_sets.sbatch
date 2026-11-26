#!/bin/bash
# Regenerate every figure/table from the canonical common sets
# (run run_build_common_sets.sbatch first).
#SBATCH --job-name=figs_common_sets
#SBATCH --partition=PARTITION
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/figs_common_sets.%j.out
#SBATCH --error=logs/figs_common_sets.%j.err

set -euo pipefail
PY=${CONDA_ENVS}/analysis/bin/python
cd "${CODE_DIR:-$SLURM_SUBMIT_DIR}"  # submit from analysis/scripts/
export MPLCONFIGDIR=/tmp/matplotlib-${SLURM_JOB_ID}
for s in 27_hierarchy_gap_modality_balanced.py 13_kircher_significant_only.py 17_fixed_tracksets_significant_only.py 21_add_linear_probing_significant.py \
         22_combined_pairwise_scatter.py 23_combined_epistasis_pr.py compose_epistasis_grid.py \
         24_abell_style_variant_prioritization.py 19_epistasis_pr_negative_subsampling.py \
         28_pairwise_baselines.py 29_distance_prevalence_figure.py 30_baseline_summary_figure.py 32_table1.py 34_negative_subsampling_combined_figure.py 35_distance_magnitude_figure.py 36_table_a2.py; do
  echo "[$(date)] ===== $s"
  "${PY}" "$s"
done
echo "[$(date)] all done"
