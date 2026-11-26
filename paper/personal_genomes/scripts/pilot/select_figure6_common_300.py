#!/usr/bin/env python3
"""Select an expression-blind, burden-balanced 300-gene Figure 6 subset.

Candidates must have defined rho_full and rho_add in all five models. They are
stratified into quartiles using the model-independent common-SNV burden, then
75 genes/quartile are selected by a fixed SHA-256 rank of (seed, gene_id).
No model performance value is used to choose among eligible genes.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATS = ROOT / "pilot_results/final/all5_gene_summary.tsv"
DEFAULT_BURDEN = ROOT / "pilot_results/final/confirmatory_400_common_variants.tsv"
DEFAULT_OUT = ROOT / "pilot_results/final/figure6_common_300_genes.tsv"
MODELS = ["nt", "evo2", "alphagenome", "enformer", "borzoi"]
SEED = 2026


def stable_rank(gene_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{gene_id}".encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    ap.add_argument("--burden", type=Path, default=DEFAULT_BURDEN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    stats = pd.read_csv(args.stats, sep="\t").query("set == 'confirmatory_400'").copy()
    valid = stats.dropna(subset=["rho_full", "rho_add"])
    counts = valid.groupby("gene_id")["model"].nunique()
    candidates = counts[counts == len(MODELS)].index
    if len(candidates) != 389:
        raise RuntimeError(f"Expected 389 five-model-evaluable candidates; found {len(candidates)}")

    burden = pd.read_csv(args.burden, sep="\t")
    burden = burden[burden["gene_id"].isin(candidates)].copy()
    if len(burden) != 389 or burden["gene_id"].nunique() != 389:
        raise RuntimeError("Burden table does not cover the 389 candidates exactly once")
    col = "n_common_snvs_maf_ge_0.05"
    burden["burden_quartile"] = pd.qcut(burden[col], q=4, labels=False, duplicates="raise") + 1
    stratum_bounds = burden.groupby("burden_quartile", observed=True)[col].agg(["min", "max"])
    burden["stratum_min_common_snvs"] = burden["burden_quartile"].map(stratum_bounds["min"])
    burden["stratum_max_common_snvs"] = burden["burden_quartile"].map(stratum_bounds["max"])
    burden["selection_hash"] = burden["gene_id"].map(stable_rank)
    selected = (
        burden.sort_values(["burden_quartile", "selection_hash"])
        .groupby("burden_quartile", observed=True, group_keys=False)
        .head(75)
        .sort_values(["burden_quartile", col, "gene_id"])
    )
    if len(selected) != 300 or not (selected.groupby("burden_quartile").size() == 75).all():
        raise RuntimeError("Selection did not yield exactly 75 genes in each of four quartiles")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.out, sep="\t", index=False)
    print(f"Wrote {args.out}: 300 genes (75 per common-SNV burden quartile)")


if __name__ == "__main__":
    main()
