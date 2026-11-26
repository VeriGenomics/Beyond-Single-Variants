#!/usr/bin/env python3
"""Summarize Abell full S4 single-variant model predictions against MPRA effects."""

from __future__ import annotations

import os
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from summarize_pair_level_variant_predictions import modality


PROJECT_DIR = Path(os.environ.get("PROJECT_ROOT", "."))

TRACK_SETS = {
    "DNase": {"DNase"},
    "DNase+H3K": {"DNase", "H3K"},
    "CAGE": {"CAGE"},
    "RNA": {"RNA"},
    "DNase+H3K+CAGE": {"DNase", "H3K", "CAGE"},
    "DNase+H3K+RNA": {"DNase", "H3K", "RNA"},
}

MODEL_LABELS = {
    "enformer": "Enformer",
    "borzoi": "Borzoi",
    "alphagenome": "AlphaGenome 16kb",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--observed",
        default=str(PROJECT_DIR / "share/abell_mpra_hg38_full/abell_single_variant_table.hg38.full.long.tsv.gz"),
    )
    ap.add_argument("--enformer", default=str(PROJECT_DIR / "abell_full_predictions_merged/enformer/predictions.long.tsv.gz"))
    ap.add_argument("--borzoi", default=str(PROJECT_DIR / "abell_full_predictions_merged/borzoi/predictions.long.tsv.gz"))
    ap.add_argument(
        "--alphagenome",
        default=str(PROJECT_DIR / "abell_full_predictions_merged/alphagenome_pt_16kb/predictions.long.tsv.gz"),
    )
    ap.add_argument("--outdir", default=str(PROJECT_DIR / "abell_full_predictions_merged/plots"))
    ap.add_argument("--tag", default="abell_full_single_variant")
    ap.add_argument("--chunksize", type=int, default=500_000)
    return ap.parse_args()


def split_variant(variant_hg38: pd.Series) -> pd.DataFrame:
    parts = variant_hg38.astype(str).str.split(":", n=3, expand=True)
    return pd.DataFrame(
        {
            "chrom": parts[0],
            "pos": pd.to_numeric(parts[1], errors="coerce").astype("Int64"),
            "ref": parts[2].str.upper(),
            "alt": parts[3].str.upper(),
        }
    )


def load_observed(path: Path) -> pd.DataFrame:
    cols = ["variant_hg38", "hg38_ref_check", "cell_type", "log2FoldChange_allele"]
    obs = pd.read_csv(path, sep="\t", usecols=cols)
    obs = obs[obs["hg38_ref_check"].eq("match") & obs["cell_type"].eq("GM12878")].copy()
    obs["observed_effect"] = pd.to_numeric(obs["log2FoldChange_allele"], errors="coerce")
    obs = obs.dropna(subset=["observed_effect"])
    obs = obs.groupby("variant_hg38", dropna=False)["observed_effect"].mean().reset_index()
    parsed = split_variant(obs["variant_hg38"])
    obs = pd.concat([obs, parsed], axis=1)
    obs["variant_id"] = (
        "abell|GM12878|" + obs["chrom"] + ":" + obs["pos"].astype(str) + ":" + obs["ref"] + ">" + obs["alt"]
    )
    obs["is_snv"] = obs["ref"].str.len().eq(1) & obs["alt"].str.len().eq(1)
    return obs[["variant_id", "variant_hg38", "observed_effect", "is_snv"]]


def prediction_reader(path: Path, model: str, chunksize: int):
    if model == "enformer":
        effect_col = "enformer_delta_log1p"
        desc_col = "description"
    elif model == "borzoi":
        effect_col = "borzoi_delta_log1p"
        desc_col = "target_description"
    elif model == "alphagenome":
        effect_col = "alphagenome_pt_effect"
        desc_col = "target_description" if "target_description" in pd.read_csv(path, sep="\t", nrows=0).columns else "description"
    else:
        raise ValueError(model)

    usecols = lambda c: c in {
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
    }
    for chunk in pd.read_csv(path, sep="\t", chunksize=chunksize, usecols=usecols):
        chunk = chunk.rename(columns={desc_col: "target_description", effect_col: "predicted_effect"})
        if "target_index" not in chunk.columns:
            for candidate in ["track_index", "global_track_index"]:
                if candidate in chunk.columns:
                    chunk["target_index"] = chunk[candidate]
                    break
        if "target_index" not in chunk.columns:
            chunk["target_index"] = chunk["target_description"]
        if model == "alphagenome":
            text_cols = [c for c in ["output_type", "target_description", "identifier", "name"] if c in chunk.columns]
            chunk["target_description"] = chunk[text_cols].fillna("").astype(str).agg(" | ".join, axis=1)
        chunk["modality"] = chunk["target_description"].map(modality)
        chunk["model"] = model
        yield chunk[["variant_id", "target_index", "modality", "predicted_effect", "model"]]


def aggregate_model(path: Path, model: str, observed: pd.DataFrame, chunksize: int) -> pd.DataFrame:
    frames = []
    obs = observed[["variant_id", "observed_effect", "is_snv"]]
    for chunk in prediction_reader(path, model, chunksize):
        joined = chunk.merge(obs, on="variant_id", how="inner")
        if joined.empty:
            continue
        for track_set, allowed in TRACK_SETS.items():
            sub = joined[joined["modality"].isin(allowed)].copy()
            if sub.empty:
                continue
            agg = (
                sub.groupby(["variant_id", "observed_effect", "is_snv"], dropna=False)
                .agg(predicted_effect=("predicted_effect", "mean"), n_tracks=("target_index", "nunique"))
                .reset_index()
            )
            agg["model"] = model
            agg["track_set"] = track_set
            frames.append(agg)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = (
        out.groupby(["variant_id", "observed_effect", "is_snv", "model", "track_set"], dropna=False)
        .agg(predicted_effect=("predicted_effect", "mean"), n_tracks=("n_tracks", "sum"))
        .reset_index()
    )
    return out


def corr(x: pd.Series, y: pd.Series, method: str) -> float:
    tmp = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(tmp) < 3:
        return float("nan")
    return float(tmp["x"].corr(tmp["y"], method=method))


def summarize(scores: pd.DataFrame, snv_only: bool) -> pd.DataFrame:
    sub = scores[scores["is_snv"]].copy() if snv_only else scores.copy()
    rows = []
    for (model, track_set), g in sub.groupby(["model", "track_set"], dropna=False):
        rows.append(
            {
                "source_table": "abell",
                "cell_type": "GM12878",
                "model": model,
                "track_set": track_set,
                "snv_only": snv_only,
                "n_variants": int(g["variant_id"].nunique()),
                "mean_n_tracks_per_variant": float(g["n_tracks"].mean()),
                "pearson_r": corr(g["predicted_effect"], g["observed_effect"], "pearson"),
                "spearman_r": corr(g["predicted_effect"], g["observed_effect"], "spearman"),
            }
        )
    return pd.DataFrame(rows).sort_values(["snv_only", "model", "track_set"])


def plot_best(summary: pd.DataFrame, outdir: Path, tag: str, snv_only: bool) -> None:
    sub = summary[summary["snv_only"].eq(snv_only)].copy()
    best = sub.sort_values("spearman_r", ascending=False).groupby("model", as_index=False).first()
    best.to_csv(outdir / f"{tag}_{'snv_only' if snv_only else 'all_available'}_best_by_model.tsv", sep="\t", index=False)
    models = [m for m in ["enformer", "borzoi", "alphagenome"] if m in set(best["model"])]
    colors = {"enformer": "#38a854", "borzoi": "#2f63b7", "alphagenome": "#a855f7"}
    x = np.arange(len(models))
    vals = [float(best[best["model"].eq(m)]["spearman_r"].iloc[0]) for m in models]
    labels = [str(best[best["model"].eq(m)]["track_set"].iloc[0]) for m in models]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    bars = ax.bar(x, vals, color=[colors[m] for m in models], edgecolor="#222222", linewidth=0.5)
    for bar, track_label in zip(bars, labels):
        y = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y + (0.015 if y >= 0 else -0.015),
            track_label,
            ha="center",
            va="bottom" if y >= 0 else "top",
            rotation=90,
            fontsize=8,
        )
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in models])
    ax.set_ylabel("Best Spearman R")
    title_suffix = "SNVs only" if snv_only else "all model-available variants"
    ax.set_title(f"Abell full single-variant MPRA benchmark ({title_suffix})")
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(min(-0.1, min(vals) - 0.08), max(0.25, max(vals) + 0.14))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{tag}_{'snv_only' if snv_only else 'all_available'}_best_by_model.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    observed = load_observed(Path(args.observed))
    observed.to_csv(outdir / f"{args.tag}_observed.tsv", sep="\t", index=False)

    scores = pd.concat(
        [
            aggregate_model(Path(args.enformer), "enformer", observed, args.chunksize),
            aggregate_model(Path(args.borzoi), "borzoi", observed, args.chunksize),
            aggregate_model(Path(args.alphagenome), "alphagenome", observed, args.chunksize),
        ],
        ignore_index=True,
    )
    scores.to_csv(outdir / f"{args.tag}_variant_scores_by_track_set.tsv.gz", sep="\t", index=False, compression="gzip")
    summary = pd.concat([summarize(scores, True), summarize(scores, False)], ignore_index=True)
    summary.to_csv(outdir / f"{args.tag}_spearman_by_track_set.tsv", sep="\t", index=False)
    plot_best(summary, outdir, args.tag, True)
    plot_best(summary, outdir, args.tag, False)

    print(f"observed_variants={len(observed)}")
    print(f"variant_score_rows={len(scores)}")
    print(f"summary_rows={len(summary)}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
