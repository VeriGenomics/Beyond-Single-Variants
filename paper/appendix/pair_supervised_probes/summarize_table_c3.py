#!/usr/bin/env python3
"""Aggregate per-model pair-supervised probe summaries into Table C3 format."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

PCTS = [0, 4, 8, 16, 40, 64, 80]
MODEL_ORDER = ["enformer", "borzoi", "alphagenome", "nt", "evo2"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", type=Path, required=True, help="Directory containing summary_*.tsv files")
    ap.add_argument("--out", type=Path, required=True, help="Output combined summary TSV path")
    args = ap.parse_args()

    files = sorted(args.in_dir.rglob("summary_*.tsv"))
    if not files:
        raise SystemExit(f"No summary_*.tsv files found under {args.in_dir}")
    df = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
    df["model_rank"] = df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    df = df.sort_values(["dataset", "subset", "mode", "model_rank"]).drop(columns=["model_rank"]).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)

    # Print Table C3-style view for primary joint mode
    for (ds, subset, mode), g in df.groupby(["dataset", "subset", "mode"], sort=False):
        print(f"\n=== {ds.upper()} | subset={subset} | mode={mode} ===")
        cols = ["model", "n_pairs", "n_loci"] + [f"rho_{p}" for p in PCTS if f"rho_{p}" in g.columns and g[f"rho_{p}"].notna().any()]
        for c in ("delta_80_0", "ci_lo", "ci_hi"):
            if c in g.columns and g[c].notna().any():
                cols.append(c)
        print(g[cols].to_string(index=False, float_format=lambda x: f"{x:+.4f}"))


if __name__ == "__main__":
    main()
