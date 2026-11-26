#!/usr/bin/env python3
"""Average Borzoi replicate Kircher variant scores and recompute Spearman."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


KEY_COLS = [
    "element",
    "element_type",
    "source_table",
    "cell_type",
    "target_gene",
    "variant_id",
    "observed_log2_effect",
    "track_set",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--rep_prefixes",
        nargs="+",
        required=True,
        help="Prefixes before .variant_scores_by_track_set.tsv.gz for each replicate.",
    )
    ap.add_argument("--out_prefix", required=True)
    return ap.parse_args()


def spearman(x: pd.Series, y: pd.Series) -> float:
    tmp = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(tmp) < 3:
        return float("nan")
    return float(tmp["x"].corr(tmp["y"], method="spearman"))


def main() -> None:
    args = parse_args()
    frames = []
    for rep_i, prefix in enumerate(args.rep_prefixes):
        path = Path(f"{prefix}.variant_scores_by_track_set.tsv.gz")
        df = pd.read_csv(path, sep="\t")
        missing = [c for c in KEY_COLS + ["predicted_effect", "n_tracks"] if c not in df.columns]
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")
        df = df[KEY_COLS + ["predicted_effect", "n_tracks"]].copy()
        df["replicate"] = rep_i
        frames.append(df)

    all_reps = pd.concat(frames, ignore_index=True)
    expected_n = len(frames)
    variant_scores = (
        all_reps.groupby(KEY_COLS, dropna=False)
        .agg(
            predicted_effect=("predicted_effect", "mean"),
            n_tracks=("n_tracks", "mean"),
            n_replicates=("replicate", "nunique"),
        )
        .reset_index()
    )
    variant_scores = variant_scores[variant_scores["n_replicates"] == expected_n].copy()
    if variant_scores.empty:
        raise ValueError("No variant scores were present in all replicates")

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    variant_scores.to_csv(
        f"{args.out_prefix}.variant_scores_by_track_set.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )

    rows: list[dict[str, object]] = []
    for (element, element_type, track_set), group in variant_scores.groupby(
        ["element", "element_type", "track_set"],
        dropna=False,
    ):
        rows.append(
            {
                "model": "borzoi",
                "element": element,
                "element_type": element_type,
                "track_set": track_set,
                "spearman_r": spearman(group["predicted_effect"], group["observed_log2_effect"]),
                "n_variants": int(len(group)),
                "mean_n_tracks_per_variant": float(group["n_tracks"].mean()),
                "n_replicates": expected_n,
            }
        )

    out = pd.DataFrame(rows).sort_values(["element_type", "element", "track_set"])
    out.to_csv(f"{args.out_prefix}.spearman_by_element.tsv", sep="\t", index=False)
    print(f"wrote={args.out_prefix}.variant_scores_by_track_set.tsv.gz")
    print(f"wrote={args.out_prefix}.spearman_by_element.tsv")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
