#!/bin/bash
set -euo pipefail

ROOT="${PROJECT_ROOT}"
ZS_SCRIPTS="${PAPER_DIR:?set PAPER_DIR to the paper folder of this repository}/zero_shot/s2f_enformer_borzoi_alphagenome/scripts"
PY="${CONDA_ENVS}/borzoi_pt/bin/python"
PRED="${ROOT}/kircher_figure10_predictions"
PLOTS="${PRED}/plots"

for rep in 0 1 2 3; do
  "${PY}" "${ZS_SCRIPTS}/summarize_kircher_figure10_predictions.py" \
    --predictions_dir "${PRED}/borzoi_rep${rep}_papermap" \
    --model borzoi \
    --out_prefix "${PRED}/borzoi_rep${rep}_papermap_4kb"

  "${PY}" "${ZS_SCRIPTS}/summarize_kircher_figure10_predictions.py" \
    --predictions_dir "${PRED}/borzoi_rep${rep}_papermap_exonrna" \
    --model borzoi \
    --out_prefix "${PRED}/borzoi_rep${rep}_papermap_exonrna"

  "${PY}" "${ZS_SCRIPTS}/combine_borzoi_centered_and_exonrna.py" \
    --centered_prefix "${PRED}/borzoi_rep${rep}_papermap_4kb" \
    --exonrna_prefix "${PRED}/borzoi_rep${rep}_papermap_exonrna" \
    --out_prefix "${PRED}/borzoi_rep${rep}_papermap_combined"
done

"${PY}" "${ZS_SCRIPTS}/ensemble_borzoi_replicates.py" \
  --rep_prefixes \
    "${PRED}/borzoi_rep0_papermap_combined" \
    "${PRED}/borzoi_rep1_papermap_combined" \
    "${PRED}/borzoi_rep2_papermap_combined" \
    "${PRED}/borzoi_rep3_papermap_combined" \
  --out_prefix "${PRED}/borzoi_ens4_papermap_combined"

"${PY}" "${ZS_SCRIPTS}/plot_kircher_figure10.py" \
  --enformer "${PRED}/enformer_4kb.spearman_by_element.tsv" \
  --borzoi "${PRED}/borzoi_ens4_papermap_combined.spearman_by_element.tsv" \
  --outdir "${PLOTS}" \
  --tag "ens4_papermap" \
  --borzoi_label "Borzoi ens4 paper-map" \
  --note "Borzoi targets follow calico/borzoi-paper satmut mappings. Scores use SNVs only; DNase/H3K are 4 kb centered windows and RNA is target-gene exon logSED."
