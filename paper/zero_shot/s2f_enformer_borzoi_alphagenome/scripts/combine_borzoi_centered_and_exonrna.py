#!/usr/bin/env python3
"""Combine Borzoi centered-window modalities with exon-aggregated RNA scores."""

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
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--centered_prefix", required=True)
    ap.add_argument("--exonrna_prefix", required=True)
    ap.add_argument("--out_prefix", required=True)
    return ap.parse_args()


def spearman(x: pd.Series, y: pd.Series) -> float:
    tmp = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(tmp) < 3:
        return float("nan")
    return float(tmp["x"].corr(tmp["y"], method="spearman"))


def main() -> None:
    args = parse_args()
    centered = pd.read_csv(f"{args.centered_prefix}.variant_scores_by_track_set.tsv.gz", sep="\t")
    exonrna = pd.read_csv(f"{args.exonrna_prefix}.variant_scores_by_track_set.tsv.gz", sep="\t")

    keep = centered[centered["track_set"].isin(["DNase", "DNase+H3K"])].copy()
    rna = exonrna[exonrna["track_set"] == "RNA"].copy()
    dh = centered[centered["track_set"] == "DNase+H3K"].copy()

    combo = dh.merge(
        rna[KEY_COLS + ["predicted_effect", "n_tracks"]],
        on=KEY_COLS,
        how="inner",
        suffixes=("_dh", "_rna"),
    )
    combo["predicted_effect"] = (
        combo["predicted_effect_dh"] * combo["n_tracks_dh"] + combo["predicted_effect_rna"] * combo["n_tracks_rna"]
    ) / (combo["n_tracks_dh"] + combo["n_tracks_rna"])
    combo["n_tracks"] = combo["n_tracks_dh"] + combo["n_tracks_rna"]
    combo["track_set"] = "DNase+H3K+RNA"
    combo = combo[KEY_COLS + ["predicted_effect", "n_tracks", "track_set"]]

    out_scores = pd.concat([keep, rna, combo], ignore_index=True, sort=False)
    out_scores = out_scores.sort_values(["element_type", "element", "track_set", "variant_id"])

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    out_scores.to_csv(
        f"{args.out_prefix}.variant_scores_by_track_set.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )

    rows: list[dict[str, object]] = []
    for (element, element_type, track_set), group in out_scores.groupby(["element", "element_type", "track_set"], dropna=False):
        rows.append(
            {
                "model": "borzoi",
                "element": element,
                "element_type": element_type,
                "track_set": track_set,
                "spearman_r": spearman(group["predicted_effect"], group["observed_log2_effect"]),
                "n_variants": int(len(group)),
                "mean_n_tracks_per_variant": float(group["n_tracks"].mean()),
            }
        )

    out = pd.DataFrame(rows).sort_values(["element_type", "element", "track_set"])
    out.to_csv(f"{args.out_prefix}.spearman_by_element.tsv", sep="\t", index=False)
    print(f"wrote={args.out_prefix}.variant_scores_by_track_set.tsv.gz")
    print(f"wrote={args.out_prefix}.spearman_by_element.tsv")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
