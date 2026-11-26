#!/usr/bin/env python3
"""Summarize Kircher Figure 10 prediction files into Spearman benchmark tables."""

from __future__ import annotations

import os
import argparse
from gzip import BadGzipFile
from pathlib import Path
import re

import pandas as pd
from pandas.errors import EmptyDataError


TRACK_SETS = {
    "DNase": {"DNase"},
    "DNase+H3K": {"DNase", "H3K"},
    "CAGE": {"CAGE"},
    "RNA": {"RNA"},
    "DNase+H3K+CAGE": {"DNase", "H3K", "CAGE"},
    "DNase+H3K+RNA": {"DNase", "H3K", "RNA"},
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions_dir", required=True)
    ap.add_argument(
        "--observed_tsv",
        default=os.environ.get("PROJECT_ROOT", ".") + "/kircher_figure10_inputs/variant_manifest.tsv",
    )
    ap.add_argument("--model", choices=["borzoi", "enformer", "alphagenome"], required=True)
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--target_mapping_tsv", default="")
    ap.add_argument("--write_joined_tracks", action="store_true")
    return ap.parse_args()


def detect_description_column(df: pd.DataFrame) -> str:
    for col in ["target_description", "description", "track_name", "name"]:
        if col in df.columns:
            return col
    raise ValueError("Prediction table has no target description column")


def detect_effect_column(df: pd.DataFrame, model: str) -> str:
    if model == "alphagenome":
        for col in ["alphagenome_pt_effect", "alphagenome_effect"]:
            if col in df.columns:
                return col
    preferred = f"{model}_delta_log1p"
    if preferred in df.columns:
        return preferred
    candidates = [c for c in df.columns if c.endswith("delta_log1p")]
    if candidates:
        return candidates[0]
    raise ValueError("Prediction table has no model delta column")


def modality(description: object) -> str:
    text = str(description).upper()
    if text.startswith("DNASE") or "DNASE:" in text or "OUTPUT_TYPE | DNASE" in text:
        return "DNase"
    if text.startswith("CAGE") or "CAGE:" in text or "OUTPUT_TYPE | CAGE" in text:
        return "CAGE"
    if "RNA" in text or "RNA-SEQ" in text or "RNA:" in text or "RNA_SEQ" in text:
        return "RNA"
    if "H3K" in text or "CHIP_HISTONE" in text:
        return "H3K"
    return "Other"


def read_one_prediction(file: Path, model: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(file, sep="\t")
    except (EmptyDataError, BadGzipFile):
        return pd.DataFrame()
    if df.empty:
        return pd.DataFrame()
    desc_col = detect_description_column(df)
    effect_col = detect_effect_column(df, model)
    keep = [
        "source_table",
        "cell_type",
        "variant_id",
        "chrom",
        "pos",
        "ref",
        "alt",
        "target_index",
        "track_index",
        "global_track_index",
        "local_index",
        "index",
        "output_type",
        desc_col,
        "identifier",
        "name",
        effect_col,
    ]
    sub = df[[c for c in keep if c in df.columns]].copy()
    sub = sub.rename(columns={desc_col: "target_description", effect_col: "predicted_effect"})
    if "target_index" not in sub.columns:
        for candidate in ["track_index", "global_track_index", "local_index", "index"]:
            if candidate in sub.columns:
                sub["target_index"] = sub[candidate]
                break
    if model == "alphagenome":
        text_cols = [
            c
            for c in ["output_type", "target_description", "identifier", "name"]
            if c in sub.columns
        ]
        sub["target_description"] = sub[text_cols].fillna("").astype(str).agg(" | ".join, axis=1)
    sub["modality"] = sub["target_description"].map(modality)
    sub["prediction_file"] = file.name
    return sub


def filter_by_target_mapping(joined: pd.DataFrame, target_mapping: pd.DataFrame | None) -> pd.DataFrame:
    if target_mapping is None or target_mapping.empty:
        return joined
    mapped = joined.merge(target_mapping, on="element", how="left")
    modality_to_pattern = {
        "DNase": "dnase_pattern",
        "H3K": "h3k_pattern",
        "CAGE": "cage_pattern",
        "RNA": "rna_pattern",
    }

    def keep_row(row: pd.Series) -> bool:
        has_mapping = any(col in row.index and pd.notna(row[col]) for col in modality_to_pattern.values())
        if not has_mapping:
            return True
        pattern_col = modality_to_pattern.get(str(row["modality"]))
        if pattern_col is None:
            return False
        pattern = row.get(pattern_col)
        if pd.isna(pattern) or str(pattern).strip() == "":
            return False
        return re.search(str(pattern), str(row["target_description"]), flags=re.IGNORECASE) is not None

    keep = mapped.apply(keep_row, axis=1)
    drop_cols = [c for c in modality_to_pattern.values() if c in mapped.columns]
    return mapped.loc[keep].drop(columns=drop_cols)


def summarize_predictions_streaming(
    path: Path,
    observed: pd.DataFrame,
    model: str,
    target_mapping: pd.DataFrame | None = None,
    joined_out: str | None = None,
) -> pd.DataFrame:
    variant_frames = []
    wrote_joined_header = False
    for file in sorted(path.glob("*.predictions.tsv.gz")):
        pred = read_one_prediction(file, model)
        if pred.empty:
            continue
        if model == "alphagenome":
            joined = pred.merge(
                observed,
                on=["source_table", "variant_id"],
                how="inner",
                suffixes=("_prediction", ""),
            )
            if "cell_type" not in joined.columns and "cell_type_prediction" in joined.columns:
                joined["cell_type"] = joined["cell_type_prediction"]
        else:
            joined = pred.merge(observed, on=["source_table", "cell_type", "variant_id"], how="inner")
        if joined.empty:
            continue
        joined = filter_by_target_mapping(joined, target_mapping)
        if joined.empty:
            continue
        if joined_out is not None:
            joined.to_csv(
                joined_out,
                sep="\t",
                index=False,
                mode="a",
                header=not wrote_joined_header,
                compression="gzip",
            )
            wrote_joined_header = True
        for track_set, allowed in TRACK_SETS.items():
            ssub = joined[joined["modality"].isin(allowed)].copy()
            if ssub.empty:
                continue
            if not allowed.issubset(set(ssub["modality"].dropna())):
                continue
            agg = (
                ssub.groupby(
                    [
                        "element",
                        "element_type",
                        "source_table",
                        "cell_type",
                        "target_gene",
                        "variant_id",
                        "observed_log2_effect",
                    ],
                    dropna=False,
                )
                .agg(predicted_effect=("predicted_effect", "mean"), n_tracks=("target_index", "nunique"))
                .reset_index()
            )
            agg["track_set"] = track_set
            variant_frames.append(agg)
    if not variant_frames:
        return pd.DataFrame()
    return pd.concat(variant_frames, ignore_index=True)


def spearman(x: pd.Series, y: pd.Series) -> float:
    tmp = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(tmp) < 3:
        return float("nan")
    return float(tmp["x"].corr(tmp["y"], method="spearman"))


def main() -> None:
    args = parse_args()
    observed = pd.read_csv(args.observed_tsv, sep="\t")
    observed_cols = [
        "source_table",
        "cell_type",
        "variant_id",
        "element",
        "element_type",
        "target_gene",
        "observed_log2_effect",
        "is_snv",
    ]
    observed = observed[[c for c in observed_cols if c in observed.columns]].copy()

    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    joined_out = f"{args.out_prefix}.joined_track_predictions.tsv.gz" if args.write_joined_tracks else None
    target_mapping = pd.read_csv(args.target_mapping_tsv, sep="\t") if args.target_mapping_tsv else None
    variant_scores = summarize_predictions_streaming(
        Path(args.predictions_dir),
        observed,
        args.model,
        target_mapping=target_mapping,
        joined_out=joined_out,
    )
    if variant_scores.empty:
        raise ValueError(f"No usable prediction rows found in {args.predictions_dir}")
    variant_scores.to_csv(f"{args.out_prefix}.variant_scores_by_track_set.tsv.gz", sep="\t", index=False, compression="gzip")

    rows: list[dict[str, object]] = []
    for (element, element_type, track_set), agg in variant_scores.groupby(
        ["element", "element_type", "track_set"],
        dropna=False,
    ):
            rows.append(
                {
                    "model": args.model,
                    "element": element,
                    "element_type": element_type,
                    "track_set": track_set,
                    "spearman_r": spearman(agg["predicted_effect"], agg["observed_log2_effect"]),
                    "n_variants": int(len(agg)),
                    "mean_n_tracks_per_variant": float(agg["n_tracks"].mean()),
                }
            )

    out = pd.DataFrame(rows).sort_values(["element_type", "element", "track_set"])
    out.to_csv(f"{args.out_prefix}.spearman_by_element.tsv", sep="\t", index=False)
    if joined_out is not None:
        print(f"wrote={joined_out}")
    print(f"wrote={args.out_prefix}.variant_scores_by_track_set.tsv.gz")
    print(f"wrote={args.out_prefix}.spearman_by_element.tsv")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
