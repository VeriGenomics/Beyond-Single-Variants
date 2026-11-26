#!/usr/bin/env python3
"""Summarize Abell/Siraj single-variant predictions against pair-derived MPRA effects."""

from __future__ import annotations

import os
import argparse
from gzip import BadGzipFile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

from compare_pred_vs_obs import observed_from_abell, observed_from_siraj


PROJECT_DIR = Path(os.environ.get("PROJECT_ROOT", "."))

TRACK_SETS = {
    "DNase": {"DNase"},
    "DNase+H3K": {"DNase", "H3K"},
    "CAGE": {"CAGE"},
    "RNA": {"RNA"},
    "DNase+H3K+CAGE": {"DNase", "H3K", "CAGE"},
    "DNase+H3K+RNA": {"DNase", "H3K", "RNA"},
}

BAR_SERIES = [
    ("enformer", "DNase", "#9ad08f", ""),
    ("enformer", "DNase+H3K", "#38a854", ""),
    ("enformer", "CAGE", "#0b7d3b", ""),
    ("enformer", "DNase+H3K+CAGE", "#075c37", ""),
    ("alphagenome", "DNase", "#d8b4fe", ""),
    ("alphagenome", "DNase+H3K", "#a855f7", ""),
    ("alphagenome", "CAGE", "#7e22ce", ""),
    ("alphagenome", "DNase+H3K+CAGE", "#581c87", ""),
    ("borzoi", "DNase", "#87ceeb", "//"),
    ("borzoi", "DNase+H3K", "#6aa4d9", "//"),
    ("borzoi", "RNA", "#9b1d20", ""),
    ("borzoi", "DNase+H3K+RNA", "#4a143f", ""),
]

MODEL_LABELS = {
    "enformer": "Enformer",
    "alphagenome": "AlphaGenome 16kb",
    "borzoi": "Borzoi",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--abell", default=str(PROJECT_DIR / "abell_pair_level_table.hg38.tsv"))
    ap.add_argument("--siraj", default=str(PROJECT_DIR / "siraj_pair_level_table.hg38.tsv"))
    ap.add_argument("--manifest_tsv", default=str(PROJECT_DIR / "prediction_inputs/variant_manifest.tsv"))
    ap.add_argument("--enformer_predictions", default=str(PROJECT_DIR / "enformer_predictions_merged/predictions.long.tsv.gz"))
    ap.add_argument("--borzoi_predictions", default=str(PROJECT_DIR / "borzoi_predictions_merged/predictions.long.tsv.gz"))
    ap.add_argument("--alphagenome_dir", default=str(PROJECT_DIR / "pair_level_predictions/alphagenome_pt_16kb"))
    ap.add_argument("--outdir", default=str(PROJECT_DIR / "pair_level_predictions/plots"))
    ap.add_argument("--tag", default="pair_level_variant_benchmark_alphagenome16")
    ap.add_argument("--snv_only", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--min_variants", type=int, default=30)
    ap.add_argument("--write_variant_scores", action="store_true")
    return ap.parse_args()


def variant_id(source_table: pd.Series, cell_type: pd.Series, chrom: pd.Series, pos: pd.Series, ref: pd.Series, alt: pd.Series) -> pd.Series:
    return source_table + "|" + cell_type + "|" + chrom + ":" + pos.astype(str) + ":" + ref + ">" + alt


def build_observed(args: argparse.Namespace) -> pd.DataFrame:
    obs = pd.concat(
        [
            observed_from_abell(Path(args.abell)),
            observed_from_siraj(Path(args.siraj)),
        ],
        ignore_index=True,
    )
    obs = obs.dropna(subset=["observed_effect"]).copy()
    obs = (
        obs.groupby(["source_table", "cell_type", "chrom", "pos", "ref", "alt"], dropna=False)["observed_effect"]
        .mean()
        .reset_index()
    )
    obs["variant_id"] = variant_id(obs["source_table"], obs["cell_type"], obs["chrom"], obs["pos"], obs["ref"], obs["alt"])

    manifest = pd.read_csv(args.manifest_tsv, sep="\t")
    manifest = manifest[["source_table", "cell_type", "variant_id", "is_snv"]].drop_duplicates()
    obs = obs.merge(manifest, on=["source_table", "cell_type", "variant_id"], how="inner")
    if args.snv_only:
        obs = obs[obs["is_snv"]].copy()
    return obs[["source_table", "cell_type", "variant_id", "observed_effect", "is_snv"]]


def modality(description: object) -> str:
    text = str(description).upper()
    if text.startswith("DNASE") or "DNASE:" in text or "OUTPUT_TYPE | DNASE" in text:
        return "DNase"
    if text.startswith("CAGE") or "CAGE:" in text or "OUTPUT_TYPE | CAGE" in text:
        return "CAGE"
    if "RNA" in text or "RNA_SEQ" in text or "RNA-SEQ" in text or "RNA:" in text:
        return "RNA"
    if "H3K" in text or "CHIP_HISTONE" in text:
        return "H3K"
    return "Other"


def read_long_prediction_file(file: Path, model: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(file, sep="\t")
    except (EmptyDataError, BadGzipFile):
        return pd.DataFrame()
    if df.empty:
        return pd.DataFrame()
    if model == "enformer":
        effect_col = "enformer_delta_log1p"
        desc_col = "description"
    elif model == "borzoi":
        effect_col = "borzoi_delta_log1p"
        desc_col = "target_description"
    elif model == "alphagenome":
        effect_col = "alphagenome_pt_effect"
        desc_col = "target_description" if "target_description" in df.columns else "description"
    else:
        raise ValueError(model)

    keep = [
        "source_table",
        "cell_type",
        "variant_id",
        "target_index",
        "track_index",
        "global_track_index",
        "output_type",
        desc_col,
        "identifier",
        "name",
        effect_col,
    ]
    sub = df[[c for c in keep if c in df.columns]].copy()
    sub = sub.rename(columns={desc_col: "target_description", effect_col: "predicted_effect"})
    if "target_index" not in sub.columns:
        for candidate in ["track_index", "global_track_index"]:
            if candidate in sub.columns:
                sub["target_index"] = sub[candidate]
                break
    if "target_index" not in sub.columns:
        sub["target_index"] = sub["target_description"]
    if model == "alphagenome":
        text_cols = [c for c in ["output_type", "target_description", "identifier", "name"] if c in sub.columns]
        sub["target_description"] = sub[text_cols].fillna("").astype(str).agg(" | ".join, axis=1)
    sub["modality"] = sub["target_description"].map(modality)
    sub["model"] = model
    return sub


def iter_model_predictions(args: argparse.Namespace, model: str):
    if model == "enformer":
        yield read_long_prediction_file(Path(args.enformer_predictions), model)
    elif model == "borzoi":
        yield read_long_prediction_file(Path(args.borzoi_predictions), model)
    elif model == "alphagenome":
        for file in sorted(Path(args.alphagenome_dir).glob("*.predictions.tsv.gz")):
            pred = read_long_prediction_file(file, model)
            if not pred.empty:
                yield pred
    else:
        raise ValueError(model)


def score_model(
    args: argparse.Namespace,
    observed: pd.DataFrame,
    model: str,
) -> pd.DataFrame:
    variant_frames = []
    for pred in iter_model_predictions(args, model):
        joined = pred.merge(
            observed,
            on=["source_table", "cell_type", "variant_id"],
            how="inner",
        )
        if joined.empty:
            continue
        for track_set, allowed in TRACK_SETS.items():
            ssub = joined[joined["modality"].isin(allowed)].copy()
            if ssub.empty:
                continue
            # Require the track-set name to mean what it says within each source/cell group.
            keep_groups = []
            for (source_table, cell_type), g in ssub.groupby(["source_table", "cell_type"], dropna=False):
                if allowed.issubset(set(g["modality"].dropna())):
                    keep_groups.append(g)
            if not keep_groups:
                continue
            ssub = pd.concat(keep_groups, ignore_index=True)
            agg = (
                ssub.groupby(
                    ["source_table", "cell_type", "variant_id", "observed_effect"],
                    dropna=False,
                )
                .agg(predicted_effect=("predicted_effect", "mean"), n_tracks=("target_index", "nunique"))
                .reset_index()
            )
            agg["model"] = model
            agg["track_set"] = track_set
            variant_frames.append(agg)
    if not variant_frames:
        return pd.DataFrame()
    return pd.concat(variant_frames, ignore_index=True)


def corr(x: pd.Series, y: pd.Series, method: str) -> float:
    tmp = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(tmp) < 3:
        return float("nan")
    return float(tmp["x"].corr(tmp["y"], method=method))


def summarize_variant_scores(variant_scores: pd.DataFrame, min_variants: int) -> pd.DataFrame:
    rows = []
    for (source_table, cell_type, model, track_set), g in variant_scores.groupby(
        ["source_table", "cell_type", "model", "track_set"], dropna=False
    ):
        if len(g) < min_variants:
            continue
        rows.append(
            {
                "source_table": source_table,
                "cell_type": cell_type,
                "model": model,
                "track_set": track_set,
                "n_variants": int(len(g)),
                "mean_n_tracks_per_variant": float(g["n_tracks"].mean()),
                "pearson_r": corr(g["predicted_effect"], g["observed_effect"], "pearson"),
                "spearman_r": corr(g["predicted_effect"], g["observed_effect"], "spearman"),
            }
        )
    return pd.DataFrame(rows).sort_values(["source_table", "cell_type", "model", "track_set"])


def plot_grouped(summary: pd.DataFrame, outdir: Path, tag: str) -> None:
    labels_df = summary[["source_table", "cell_type"]].drop_duplicates().sort_values(["source_table", "cell_type"])
    labels = [f"{r.source_table}\n{r.cell_type}" for r in labels_df.itertuples(index=False)]
    active_series = [series for series in BAR_SERIES if ((summary["model"] == series[0]) & (summary["track_set"] == series[1])).any()]
    x = np.arange(len(labels)) * 1.45
    group_width = 0.82
    bar_width = group_width / max(1, len(active_series))
    offsets = (np.arange(len(active_series)) - (len(active_series) - 1) / 2) * bar_width

    fig, ax = plt.subplots(figsize=(16, 6.4))
    for i, (model, track_set, color, hatch) in enumerate(active_series):
        vals = []
        for row in labels_df.itertuples(index=False):
            hit = summary[
                summary["source_table"].eq(row.source_table)
                & summary["cell_type"].eq(row.cell_type)
                & summary["model"].eq(model)
                & summary["track_set"].eq(track_set)
            ]
            vals.append(float(hit["spearman_r"].iloc[0]) if not hit.empty else np.nan)
        ax.bar(
            x + offsets[i],
            vals,
            width=bar_width,
            color=color,
            hatch=hatch,
            edgecolor="#1d1d1d",
            linewidth=0.35,
            label=f"{MODEL_LABELS.get(model, model)}: {track_set}",
        )

    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_xlim(x[0] - 0.9, x[-1] + 0.9)
    ax.set_ylabel("Spearman R")
    ymax = max(0.25, float(summary["spearman_r"].max()) + 0.08)
    ymin = min(-0.25, float(summary["spearman_r"].min()) - 0.08)
    ax.set_ylim(ymin, ymax)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Abell/Siraj single-variant MPRA benchmark")
    fig.legend(loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.04))
    fig.text(
        0.5,
        0.015,
        "Observed effects are pair-derived single-variant MPRA effects. Plots use SNVs only for model comparability; AlphaGenome predictions were run for all lifted/ref-match variants.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{tag}_grouped_spearman.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_best(summary: pd.DataFrame, outdir: Path, tag: str) -> None:
    keep = {"DNase", "DNase+H3K", "CAGE", "DNase+H3K+CAGE", "RNA", "DNase+H3K+RNA"}
    sub = summary[summary["track_set"].isin(keep)].copy()
    best = (
        sub.sort_values("spearman_r", ascending=False)
        .groupby(["source_table", "cell_type", "model"], as_index=False)
        .first()
    )
    best.to_csv(outdir / f"{tag}_best_by_model.tsv", sep="\t", index=False)

    labels_df = summary[["source_table", "cell_type"]].drop_duplicates().sort_values(["source_table", "cell_type"])
    labels = [f"{r.source_table}\n{r.cell_type}" for r in labels_df.itertuples(index=False)]
    models = [m for m in ["enformer", "alphagenome", "borzoi"] if m in set(best["model"])]
    colors = {"enformer": "#38a854", "alphagenome": "#a855f7", "borzoi": "#2f63b7"}
    x = np.arange(len(labels)) * 1.25
    width = 0.78 / max(1, len(models))
    fig, ax = plt.subplots(figsize=(12, 5.8))
    for j, model in enumerate(models):
        vals = []
        label_texts = []
        for row in labels_df.itertuples(index=False):
            hit = best[
                best["source_table"].eq(row.source_table)
                & best["cell_type"].eq(row.cell_type)
                & best["model"].eq(model)
            ]
            vals.append(float(hit["spearman_r"].iloc[0]) if not hit.empty else np.nan)
            label_texts.append(str(hit["track_set"].iloc[0]) if not hit.empty else "")
        bars = ax.bar(
            x + (j - (len(models) - 1) / 2) * width,
            vals,
            width=width,
            color=colors[model],
            edgecolor="#1d1d1d",
            linewidth=0.4,
            label=MODEL_LABELS.get(model, model),
        )
        for bar, track_label in zip(bars, label_texts):
            if not np.isfinite(bar.get_height()):
                continue
            y = bar.get_height()
            va = "bottom" if y >= 0 else "top"
            offset = 0.012 if y >= 0 else -0.012
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y + offset,
                track_label.replace("DNase+", "D+").replace("+CAGE", "+C").replace("+RNA", "+R"),
                ha="center",
                va=va,
                fontsize=7,
                rotation=90,
            )
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Best Spearman R")
    ymax = max(0.25, float(best["spearman_r"].max()) + 0.15)
    ymin = min(-0.25, float(best["spearman_r"].min()) - 0.1)
    ax.set_ylim(ymin, ymax)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Best track-set per model")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.82))
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{tag}_best_by_model.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    observed = build_observed(args)
    observed.to_csv(outdir / f"{args.tag}_observed_single_variant_effects.tsv", sep="\t", index=False)

    variant_scores = pd.concat(
        [score_model(args, observed, model) for model in ["enformer", "alphagenome", "borzoi"]],
        ignore_index=True,
    )
    if args.write_variant_scores:
        variant_scores.to_csv(
            outdir / f"{args.tag}_variant_scores_by_track_set.tsv.gz",
            sep="\t",
            index=False,
            compression="gzip",
        )
    summary = summarize_variant_scores(variant_scores, args.min_variants)
    summary.to_csv(outdir / f"{args.tag}_spearman_by_source_cell.tsv", sep="\t", index=False)
    plot_grouped(summary, outdir, args.tag)
    plot_best(summary, outdir, args.tag)
    print(f"observed_variants={len(observed)}")
    print(f"variant_score_rows={len(variant_scores)}")
    print(f"summary_rows={len(summary)}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
