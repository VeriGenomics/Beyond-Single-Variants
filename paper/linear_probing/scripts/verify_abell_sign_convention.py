#!/usr/bin/env python3
"""Empirically establish the REF/ALT orientation of Abell's log2FoldChange_allele.

Local documentation never states the direction of Abell's DESeq2 allelic contrast, and the shared
protocol forbids guessing it. This cross-checks the single-variant table against the *independent*
pair table: if log2FoldChange_allele is ALT-minus-REF, it must correlate positively with
(activity_var{i} - activity_expr), i.e. the ALT-carrying haplotype's activity relative to the
reference haplotype. Both variant slots are tested separately as independent replicates.

Result recorded in PROBING_PROTOCOL.yaml (labels.abell.sign_convention).
"""
import os
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr, pearsonr

H = Path(os.environ.get("PROBING_SOURCE_DATA", "."))
s = pd.read_csv(f"{H}/data/abell_single_variant_table.hg38.full.long.tsv.gz", sep="\t", low_memory=False)
p = pd.read_csv(f"{H}/data/abell_pair_level_table.hg38.tsv", sep="\t", low_memory=False)

effect = s.dropna(subset=["log2FoldChange_allele"]).groupby("variant_hg38").log2FoldChange_allele.mean()

for i in (1, 2):
    vk = (p[f"chrom{i}"].astype(str) + ":" + p[f"pos{i}"].astype(str) + ":"
          + p[f"ref{i}"].astype(str) + ":" + p[f"alt{i}"].astype(str))
    eff = vk.map(effect)
    delta = p[f"activity_var{i}"] - p["activity_expr"]
    m = eff.notna() & delta.notna()
    print(f"variant{i}: n={m.sum()}  spearman={spearmanr(eff[m], delta[m]).correlation:+.4f}  "
          f"pearson={pearsonr(eff[m], delta[m])[0]:+.4f}")

print("\nBoth positive => log2FoldChange_allele is oriented ALT-minus-REF; no sign flip applied.")
