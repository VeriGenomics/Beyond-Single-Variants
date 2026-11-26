#!/usr/bin/env python3
"""Compute the primary, modality-balanced DNase/ATAC + H3K benchmark.

For each variant or variant pair, tracks are first averaged within two
modalities: accessibility (DNase or ATAC) and histone marks (H3K/CHIP_HISTONE).
The primary score is the equally weighted mean of those two modality means.
Correlations use the intersection of examples scored by all three track models.
"""

from __future__ import annotations

import os
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


PROJECT = Path(os.environ.get("PROJECT_ROOT", "."))
PREDICTION_TABLES = Path(os.environ.get("PREDICTION_TABLES", PROJECT / "prediction_tables"))
OUT = Path(os.environ.get("PAPER_OUTPUTS", PROJECT / "paper_outputs"))
MODELS = ("enformer", "borzoi", "alphagenome")

SINGLE_FILES = {
    "abell": PROJECT / "share/abell_full_single_variant_minimal_share/data/abell_full_single_variant_variant_scores_by_track_set.tsv.gz",
    "siraj": PROJECT / "share/siraj_full_single_variant_minimal_share/data/siraj_full_single_variant_variant_scores_by_track_set.tsv.gz",
}
KIRCHER_FILES = {
    "enformer": PROJECT / "kircher_figure10_predictions/enformer_4kb.variant_scores_by_track_set.tsv.gz",
    "borzoi": PROJECT / "kircher_figure10_predictions/borzoi_ens4_papermap_combined.variant_scores_by_track_set.tsv.gz",
    "alphagenome": PROJECT / "kircher_figure10_predictions/alphagenome_pt_16kb_papermap_require_all.variant_scores_by_track_set.tsv.gz",
}
PAIR_ROOT = PREDICTION_TABLES / "pair_haplotype/zero_shot"
PAIR_TRUTH_FILE = PROJECT / "share/pair_level_prediction_figures_minimal_share/tables/pair_level_trackset_pair_scores.tsv.gz"


def correlations(x: pd.Series, y: pd.Series) -> dict[str, float | int]:
    z = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    if len(z) < 3:
        return {"n": len(z), "spearman_rho": np.nan, "spearman_p": np.nan, "pearson_r": np.nan, "pearson_p": np.nan}
    sr = stats.spearmanr(z["x"], z["y"])
    pr = stats.pearsonr(z["x"], z["y"])
    return {
        "n": len(z),
        "spearman_rho": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
    }


def balanced_from_tracksets(df: pd.DataFrame, keys: list[str], effect: str, ntracks: str) -> pd.DataFrame:
    """Recover separate H3K mean from DNase and pooled DNase+H3K rows."""
    df = df[df["track_set"].isin(["DNase", "DNase+H3K"])].copy()
    val = df.pivot_table(index=keys, columns="track_set", values=effect, aggfunc="first")
    num = df.pivot_table(index=keys, columns="track_set", values=ntracks, aggfunc="first")
    z = val.join(num, lsuffix="_effect", rsuffix="_n").reset_index()
    z = z.rename(
        columns={
            "DNase_effect": "accessibility_mean",
            "DNase+H3K_effect": "pooled_mean",
            "DNase_n": "n_accessibility_tracks",
            "DNase+H3K_n": "n_total_tracks",
        }
    )
    z["n_histone_tracks"] = z["n_total_tracks"] - z["n_accessibility_tracks"]
    z = z[z["n_histone_tracks"] > 0].copy()
    z["histone_mean"] = (
        z["pooled_mean"] * z["n_total_tracks"]
        - z["accessibility_mean"] * z["n_accessibility_tracks"]
    ) / z["n_histone_tracks"]
    z["primary_score"] = (z["accessibility_mean"] + z["histone_mean"]) / 2.0
    return z


def read_single_balanced(path: Path, dataset: str, chunksize: int) -> pd.DataFrame:
    key_cols = (["cell_type"] if dataset == "siraj" else []) + ["variant_id", "model"]
    usecols = key_cols + ["observed_effect", "is_snv", "track_set", "predicted_effect", "n_tracks"]
    pieces = []
    carry = pd.DataFrame()
    for chunk in pd.read_csv(path, sep="\t", usecols=usecols, chunksize=chunksize, low_memory=False):
        if not carry.empty:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        last_key = tuple(chunk.iloc[-1][c] for c in key_cols)
        last_mask = np.logical_and.reduce([chunk[c].eq(v).to_numpy() for c, v in zip(key_cols, last_key)])
        carry = chunk.loc[last_mask].copy()
        work = chunk.loc[~last_mask]
        work = work[work["is_snv"].astype(str).str.lower().isin(["true", "1"])]
        work = work[work["track_set"].isin(["DNase", "DNase+H3K"])]
        if not work.empty:
            keys = key_cols + ["observed_effect"]
            pieces.append(balanced_from_tracksets(work, keys, "predicted_effect", "n_tracks"))
    if not carry.empty:
        carry = carry[carry["is_snv"].astype(str).str.lower().isin(["true", "1"])]
        if not carry.empty:
            pieces.append(balanced_from_tracksets(carry, key_cols + ["observed_effect"], "predicted_effect", "n_tracks"))
    out = pd.concat(pieces, ignore_index=True)
    out["dataset"] = dataset
    out["cell_type"] = out.get("cell_type", "GM12878")
    out["model"] = out["model"].replace({"alphagenome_pt": "alphagenome"})
    return out


def read_kircher_balanced() -> pd.DataFrame:
    pieces = []
    for model, path in KIRCHER_FILES.items():
        df = pd.read_csv(path, sep="\t", low_memory=False)
        keys = ["element", "cell_type", "variant_id", "observed_log2_effect"]
        z = balanced_from_tracksets(df, keys, "predicted_effect", "n_tracks")
        z["model"] = model
        pieces.append(z.rename(columns={"observed_log2_effect": "observed_effect"}))
    out = pd.concat(pieces, ignore_index=True)
    out["dataset"] = "kircher"
    return out


def restrict_common_coverage(df: pd.DataFrame, example_cols: list[str]) -> pd.DataFrame:
    counts = df.groupby(example_cols, dropna=False)["model"].nunique()
    common = counts[counts == len(MODELS)].reset_index()[example_cols]
    return df.merge(common, on=example_cols, how="inner")


def summarize_single(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    example_cols = ["dataset", "cell_type", "variant_id"]
    df = restrict_common_coverage(df, example_cols)
    for dataset, dsub in df.groupby("dataset", sort=False):
        groups = [(ct, sub) for ct, sub in dsub.groupby("cell_type", sort=False)]
        if dataset in {"siraj", "kircher"}:
            groups.append(("pooled", dsub))
        for group, gsub in groups:
            for model, msub in gsub.groupby("model", sort=False):
                rows.append(
                    {
                        "task": "single_variant",
                        "dataset": dataset,
                        "truth": "observed_allelic_effect",
                        "group": group,
                        "model": model,
                        **correlations(msub["observed_effect"], msub["primary_score"]),
                    }
                )
    return pd.DataFrame(rows)


def classify_modality(df: pd.DataFrame) -> pd.Series:
    desc = df.get("target_description", pd.Series("", index=df.index)).fillna("").astype(str).str.upper()
    output = df.get("output_type", pd.Series("", index=df.index)).fillna("").astype(str).str.upper()
    access = output.isin(["DNASE", "ATAC"]) | desc.str.contains(r"DNASE|ATAC", regex=True)
    histone = output.eq("CHIP_HISTONE") | desc.str.contains("H3K", regex=False)
    return pd.Series(np.where(access, "accessibility", np.where(histone, "histone", "other")), index=df.index)


def read_pair_balanced(path: Path, dataset: str, model: str, chunksize: int) -> pd.DataFrame:
    header = pd.read_csv(path, sep="\t", nrows=0).columns.tolist()
    wanted = {"pair_id", "cell_type", "predicted_epsilon", "target_description", "output_type"}
    usecols = [c for c in header if c in wanted]
    pieces = []
    carry = pd.DataFrame()
    key_cols = ["pair_id", "cell_type"]

    def process(work: pd.DataFrame) -> None:
        if work.empty:
            return
        work = work.copy()
        work["modality"] = classify_modality(work)
        work = work[work["modality"].isin(["accessibility", "histone"])]
        agg = (
            work.groupby(key_cols + ["modality"], dropna=False)["predicted_epsilon"]
            .mean()
            .unstack("modality")
            .dropna(subset=["accessibility", "histone"])
            .reset_index()
        )
        agg["primary_score"] = (agg["accessibility"] + agg["histone"]) / 2.0
        pieces.append(agg[key_cols + ["primary_score"]])

    for chunk in pd.read_csv(path, sep="\t", usecols=usecols, chunksize=chunksize, low_memory=False):
        if not carry.empty:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        last_pair, last_cell = chunk.iloc[-1][key_cols]
        last_mask = chunk["pair_id"].eq(last_pair) & chunk["cell_type"].eq(last_cell)
        carry = chunk.loc[last_mask].copy()
        process(chunk.loc[~last_mask])
    process(carry)
    out = pd.concat(pieces, ignore_index=True)
    out["dataset"] = dataset
    out["model"] = model
    return out


def read_pair_truth() -> pd.DataFrame:
    cols = [
        "dataset", "cell_type", "pair_id", "abell_mpra_epsilon",
        "siraj_mpra_epsilon", "siraj_style_activity_recode_epsilon",
    ]
    truth = pd.read_csv(PAIR_TRUTH_FILE, sep="\t", usecols=cols, low_memory=False)
    return truth.drop_duplicates(["dataset", "cell_type", "pair_id"])


def summarize_pairs(df: pd.DataFrame) -> pd.DataFrame:
    truth = read_pair_truth()
    df = df.merge(truth, on=["dataset", "cell_type", "pair_id"], how="left")
    df = restrict_common_coverage(df, ["dataset", "cell_type", "pair_id"])
    truth_specs = {
        "abell": [("abell_mpra_epsilon", "official")],
        "siraj": [
            ("siraj_mpra_epsilon", "official_subset"),
            ("siraj_style_activity_recode_epsilon", "full_activity_recode"),
        ],
    }
    rows = []
    for dataset, specs in truth_specs.items():
        dsub = df[df["dataset"] == dataset]
        for truth_col, truth_label in specs:
            groups = [(ct, sub) for ct, sub in dsub.groupby("cell_type", sort=False)]
            if dataset == "siraj":
                groups.append(("pooled", dsub))
            for group, gsub in groups:
                for model, msub in gsub.groupby("model", sort=False):
                    rows.append(
                        {
                            "task": "pair_interaction",
                            "dataset": dataset,
                            "truth": truth_label,
                            "group": group,
                            "model": model,
                            **correlations(msub[truth_col], msub["primary_score"]),
                        }
                    )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunksize", type=int, default=500_000)
    ap.add_argument(
        "--output",
        type=Path,
        default=OUT / "tables/primary_dnase_atac_h3k_modality_balanced_correlations.tsv",
    )
    args = ap.parse_args()

    single = [read_single_balanced(path, dataset, args.chunksize) for dataset, path in SINGLE_FILES.items()]
    single.append(read_kircher_balanced())
    single_summary = summarize_single(pd.concat(single, ignore_index=True))

    pair_scores = []
    for dataset in ["abell", "siraj"]:
        for model_dir, model in [("enformer", "enformer"), ("borzoi", "borzoi"), ("alphagenome", "alphagenome")]:
            path = PAIR_ROOT / dataset / model_dir / "raw_all_scored_tracks_pair_long.tsv.gz"
            pair_scores.append(read_pair_balanced(path, dataset, model, args.chunksize))
    pair_summary = summarize_pairs(pd.concat(pair_scores, ignore_index=True))

    result = pd.concat([single_summary, pair_summary], ignore_index=True)
    result["score_definition"] = "0.5 * mean(DNase/ATAC tracks) + 0.5 * mean(H3K histone tracks); common three-model coverage"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, sep="\t", index=False)
    print(result.to_string(index=False))
    print(f"wrote={args.output}")


if __name__ == "__main__":
    main()
