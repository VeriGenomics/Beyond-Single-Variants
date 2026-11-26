#!/usr/bin/env python3
"""Deterministically select 400 NEW genes (the confirmatory set) from the
3,159 genes not already in the 100-gene pilot. Same selection discipline as
the pilot: gene_id only, no model/expression-performance signal.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-genes", type=int, default=400)
    ap.add_argument("--genes-tsv", default=str(ROOT / "manifests/genes.tsv"))
    ap.add_argument("--pilot-genes-tsv", default=str(ROOT / "manifests/pilot_100_genes.tsv"))
    ap.add_argument("--out", default=str(ROOT / "manifests/confirmatory_400_genes.tsv"))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    genes = pd.read_csv(args.genes_tsv, sep="\t", dtype={"chromosome": str})
    pilot_ids = set(pd.read_csv(args.pilot_genes_tsv, sep="\t")["gene_id"])

    remaining = genes[~genes["gene_id"].isin(pilot_ids)].reset_index(drop=True)
    assert len(remaining) == len(genes) - len(pilot_ids), "pilot genes not a clean subset of the full gene list"

    rng = np.random.default_rng(args.seed)
    chosen_idx = rng.choice(len(remaining), size=args.n_genes, replace=False)
    confirmatory = remaining.iloc[np.sort(chosen_idx)].reset_index(drop=True)
    confirmatory = confirmatory.sort_values("gene_id").reset_index(drop=True)

    assert confirmatory["gene_id"].is_unique
    assert len(confirmatory) == args.n_genes
    assert not set(confirmatory["gene_id"]) & pilot_ids, "confirmatory set overlaps the pilot set"

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    confirmatory.to_csv(args.out, sep="\t", index=False)
    print(f"seed={args.seed} n_genes={len(confirmatory)} n_remaining_pool={len(remaining)} wrote={args.out}")


if __name__ == "__main__":
    main()
