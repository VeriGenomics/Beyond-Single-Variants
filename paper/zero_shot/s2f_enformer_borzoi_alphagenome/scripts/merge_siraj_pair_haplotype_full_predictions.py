#!/usr/bin/env python3
"""Merge Siraj pair-haplotype full prediction shards and sanity-check epsilon."""

from __future__ import annotations

import os
import argparse
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(os.environ.get("PROJECT_ROOT", "."))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default=str(PROJECT_DIR / "siraj_pair_haplotype_predictions/model_full"))
    ap.add_argument("--tag", default="full")
    ap.add_argument("--num_shards", type=int, default=44)
    return ap.parse_args()


def merge_model(indir: Path, model: str, tag: str, num_shards: int) -> None:
    model_dir = indir / model
    pieces = []
    missing = []
    for shard_index in range(num_shards):
        path = model_dir / f"{tag}_shard{shard_index:05d}_of{num_shards:05d}_pair_haplotype_predictions.tsv.gz"
        if not path.exists():
            missing.append(str(path))
            continue
        pieces.append(pd.read_csv(path, sep="\t"))
    if missing:
        raise FileNotFoundError(f"{model} missing {len(missing)} shards; first missing: {missing[0]}")
    merged = pd.concat(pieces, ignore_index=True)
    calc = merged["S11"] - merged["S10"] - merged["S01"] + merged["S00"]
    max_diff = (calc - merged["predicted_epsilon"]).abs().max()
    out = model_dir / f"{tag}_pair_haplotype_predictions.long.tsv.gz"
    merged.to_csv(out, sep="\t", index=False, compression="gzip")
    pair_summary = (
        merged.groupby(["model", "pair_id", "pair_row_index", "cell_type"], dropna=False)
        .agg(
            n_tracks=("predicted_epsilon", "size"),
            mean_predicted_epsilon=("predicted_epsilon", "mean"),
            median_predicted_epsilon=("predicted_epsilon", "median"),
            observed_epsilon_from_activity=("observed_epsilon_from_activity", "first"),
            siraj_mpra_epsilon=("siraj_mpra_epsilon", "first"),
        )
        .reset_index()
    )
    pair_summary.to_csv(model_dir / f"{tag}_pair_haplotype_pair_summary.tsv", sep="\t", index=False)
    print(
        f"model={model} shards={len(pieces)} rows={len(merged)} pairs={merged['pair_id'].nunique()} "
        f"max_epsilon_diff={max_diff:.6g} out={out}"
    )


def main() -> None:
    args = parse_args()
    indir = Path(args.indir)
    for model in ["enformer", "borzoi", "alphagenome_pt"]:
        merge_model(indir, model, args.tag, args.num_shards)


if __name__ == "__main__":
    main()
