#!/usr/bin/env python3
"""Deterministically select 100 pilot genes from the 3,259-gene manifest.

Selection uses a fixed seed and gene_id only -- no model or expression
performance signal is used, as required for an unbiased compute pilot.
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
    ap.add_argument("--n-genes", type=int, default=100)
    ap.add_argument("--genes-tsv", default=str(ROOT / "manifests/genes.tsv"))
    ap.add_argument("--out", default=str(ROOT / "manifests/pilot_100_genes.tsv"))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    genes = pd.read_csv(args.genes_tsv, sep="\t", dtype={"chromosome": str})
    rng = np.random.default_rng(args.seed)
    chosen_idx = rng.choice(len(genes), size=args.n_genes, replace=False)
    pilot = genes.iloc[np.sort(chosen_idx)].reset_index(drop=True)
    pilot = pilot.sort_values("gene_id").reset_index(drop=True)
    assert pilot["gene_id"].is_unique
    assert len(pilot) == args.n_genes
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pilot.to_csv(args.out, sep="\t", index=False)
    print(f"seed={args.seed} n_genes={len(pilot)} wrote={args.out}")


if __name__ == "__main__":
    main()
