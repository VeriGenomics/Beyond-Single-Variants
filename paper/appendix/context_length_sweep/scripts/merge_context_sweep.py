#!/usr/bin/env python3
"""Merge AlphaGenome context-sweep shards into the share-folder file layout.

Same aggregation as scripts/merge_{abell,siraj}_pair_haplotype_full_predictions.py
(per pair x cell type: n_tracks, mean/median predicted_epsilon over selected tracks),
written as the two files the paper's evaluation reads from
pair_haplotype/zero_shot/{dataset}/alphagenome/:
    raw_all_scored_tracks_pair_long.tsv.gz   (= merged long table)
    pair_summary.tsv
plus the per-cell-type track manifests, into predictions/{dataset}/{width}/merged/.
"""

from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SWEEP = (_PT / "context_length_sweep")
DEFAULT_SHARDS = {"abell": 10, "siraj": 44}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["abell", "siraj"], required=True)
    ap.add_argument("--width", required=True)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--num_shards", type=int, default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    num_shards = args.num_shards or DEFAULT_SHARDS[args.dataset]
    model_dir = SWEEP / "predictions" / args.dataset / args.width / "alphagenome_pt"
    out_dir = SWEEP / "predictions" / args.dataset / args.width / "merged"
    pieces, missing = [], []
    for i in range(num_shards):
        path = model_dir / f"{args.tag}_shard{i:05d}_of{num_shards:05d}_pair_haplotype_predictions.tsv.gz"
        if path.exists():
            pieces.append(pd.read_csv(path, sep="\t"))
        else:
            missing.append(path.name)
    if missing:
        raise FileNotFoundError(f"{args.dataset} {args.width}: missing {len(missing)} shards, e.g. {missing[0]}")
    merged = pd.concat(pieces, ignore_index=True)
    calc = merged["S11"] - merged["S10"] - merged["S01"] + merged["S00"]
    max_diff = float((calc - merged["predicted_epsilon"]).abs().max())
    widths = (merged["interval_end"] - merged["interval_start"]).unique().tolist()

    epsilon_col = "siraj_mpra_epsilon" if args.dataset == "siraj" else "abell_mpra_epsilon"
    epsilon_src = "siraj_mpra_epsilon" if args.dataset == "siraj" else "mpra_epsilon"
    pair_summary = (
        merged.groupby(["model", "pair_id", "pair_row_index", "cell_type"], dropna=False)
        .agg(
            n_tracks=("predicted_epsilon", "size"),
            mean_predicted_epsilon=("predicted_epsilon", "mean"),
            median_predicted_epsilon=("predicted_epsilon", "median"),
            observed_epsilon_from_activity=("observed_epsilon_from_activity", "first"),
            **{epsilon_col: (epsilon_src, "first")},
        )
        .reset_index()
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_dir / "raw_all_scored_tracks_pair_long.tsv.gz", sep="\t", index=False, compression="gzip")
    pair_summary.to_csv(out_dir / "pair_summary.tsv", sep="\t", index=False)
    if args.dataset == "siraj":
        # Siraj epsilon sign convention: measured columns -> ref/alt convention; released value kept in
        # *_siraj_released (see ../../siraj_epsilon_sign_fix/README.md). Model predictions are untouched.
        sys.path.insert(0, str(_PAPER / "appendix" / "siraj_epsilon_sign_fix" / "scripts"))
        from fix_siraj_epsilon_sign import harmonise_file
        from siraj_sign import ROOT, load_sign_table, sign_maps
        maps = sign_maps(load_sign_table())
        for p in [out_dir / "pair_summary.tsv", out_dir / "raw_all_scored_tracks_pair_long.tsv.gz"]:
            print(harmonise_file(p.relative_to(ROOT), "pair_row_id", maps))
    for manifest in sorted(model_dir.glob("alphagenome_pt_*.track_manifest.tsv")):
        shutil.copy2(manifest, out_dir / manifest.name)

    # All-track sidecar (--save_all_tracks): concatenate shards in shard order.
    npz_paths = [model_dir / f"{args.tag}_shard{i:05d}_of{num_shards:05d}_all_tracks_scores.npz" for i in range(num_shards)]
    if all(p.exists() for p in npz_paths):
        parts = [np.load(p) for p in npz_paths]
        keys = [k for k in parts[0].files if k != "haplotypes"]
        combined = {k: np.concatenate([p[k] for p in parts]) for k in keys}
        combined["haplotypes"] = parts[0]["haplotypes"]
        np.savez(out_dir / "all_tracks_scores.npz", **combined)
        shutil.copy2(model_dir / "alphagenome_pt_all_tracks_manifest.tsv", out_dir / "all_tracks_manifest.tsv")
        print(f"all_tracks_scores: shape={combined['scores'].shape}")
    elif any(p.exists() for p in npz_paths):
        raise FileNotFoundError("some but not all all-track sidecar shards exist")
    print(
        f"dataset={args.dataset} width={args.width} interval_bp={widths} shards={len(pieces)} rows={len(merged)} "
        f"pair_rows={len(pair_summary)} max_epsilon_diff={max_diff:.3g} out={out_dir}"
    )


if __name__ == "__main__":
    main()
