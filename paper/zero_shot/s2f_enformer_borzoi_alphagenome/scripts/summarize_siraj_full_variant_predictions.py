#!/usr/bin/env python3
"""Summarize Siraj full single-variant predictions against MPRA log2Skew."""

from __future__ import annotations

import os
import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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

MODEL_ORDER = ["enformer", "borzoi", "alphagenome"]
TRACK_ORDER = ["DNase", "DNase+H3K", "CAGE", "RNA", "DNase+H3K+CAGE", "DNase+H3K+RNA"]
CELL_ORDER = ["A549", "HCT116", "HepG2", "K562", "SK-N-SH"]

TRACK_COLORS = {
    "DNase": "#86bf91",
    "DNase+H3K": "#3c9f5a",
    "CAGE": "#7e5bef",
    "RNA": "#b33a3a",
    "DNase+H3K+CAGE": "#4d2f91",
    "DNase+H3K+RNA": "#4a143f",
}

MODEL_COLORS = {
    "enformer": "#38a854",
    "borzoi": "#2f63b7",
    "alphagenome": "#a855f7",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--observed",
        default=str(PROJECT_DIR / "share/siraj_mpra_hg38_full/siraj_single_variant_table.hg38.full.long.tsv.gz"),
    )
    ap.add_argument(
        "--enformer",
        default=str(PROJECT_DIR / "siraj_full_predictions_merged/enformer/predictions.long.tsv.gz"),
    )
    ap.add_argument(
        "--borzoi",
        default=str(PROJECT_DIR / "siraj_full_predictions_merged/borzoi/predictions.long.tsv.gz"),
    )
    ap.add_argument(
        "--alphagenome",
        default=str(PROJECT_DIR / "siraj_full_predictions_merged/alphagenome_pt_16kb/predictions.long.tsv.gz"),
    )
    ap.add_argument("--outdir", default=str(PROJECT_DIR / "siraj_full_predictions_merged/plots"))
    ap.add_argument("--share_dir", default=str(PROJECT_DIR / "share/siraj_full_single_variant_minimal_share"))
    ap.add_argument("--tag", default="siraj_full_single_variant")
    ap.add_argument("--chunksize", type=int, default=500_000)
    ap.add_argument("--make_share", action=argparse.BooleanOptionalAction, default=True)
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
    cols = ["variant_hg38", "hg38_ref_check", "cell_type", "log2Skew"]
    obs = pd.read_csv(path, sep="\t", usecols=cols)
    obs = obs[obs["hg38_ref_check"].astype(str).str.lower().eq("match")].copy()
    obs["observed_effect"] = pd.to_numeric(obs["log2Skew"], errors="coerce")
    obs = obs.dropna(subset=["observed_effect"])
    obs = (
        obs.groupby(["cell_type", "variant_hg38"], dropna=False)["observed_effect"]
        .mean()
        .reset_index()
    )
    parsed = split_variant(obs["variant_hg38"])
    obs = pd.concat([obs, parsed], axis=1)
    obs["variant_id"] = (
        "siraj|"
        + obs["cell_type"].astype(str)
        + "|"
        + obs["chrom"].astype(str)
        + ":"
        + obs["pos"].astype(str)
        + ":"
        + obs["ref"].astype(str)
        + ">"
        + obs["alt"].astype(str)
    )
    obs["is_snv"] = obs["ref"].str.len().eq(1) & obs["alt"].str.len().eq(1)
    return obs[["cell_type", "variant_id", "variant_hg38", "observed_effect", "is_snv"]]


def modality(description: object) -> str:
    text = str(description).upper()
    if text.startswith("DNASE") or "DNASE:" in text or "OUTPUT_TYPE | DNASE" in text:
        return "DNase"
    if text.startswith("ATAC") or " ATAC" in text or "| ATAC" in text:
        return "DNase"
    if text.startswith("CAGE") or "CAGE:" in text or "OUTPUT_TYPE | CAGE" in text:
        return "CAGE"
    if "RNA" in text or "RNA_SEQ" in text or "RNA-SEQ" in text or "RNA:" in text:
        return "RNA"
    if "H3K" in text or "CHIP_HISTONE" in text:
        return "H3K"
    return "Other"


def prediction_reader(path: Path, model: str, chunksize: int):
    if model == "enformer":
        effect_col = "enformer_delta_log1p"
        desc_col = "description"
    elif model == "borzoi":
        effect_col = "borzoi_delta_log1p"
        desc_col = "target_description"
    elif model == "alphagenome":
        header = pd.read_csv(path, sep="\t", nrows=0).columns
        effect_col = "alphagenome_pt_effect"
        desc_col = "target_description" if "target_description" in header else "description"
    else:
        raise ValueError(model)

    usecols = lambda c: c in {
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
        yield chunk[["cell_type", "variant_id", "target_index", "modality", "predicted_effect", "model"]]


def aggregate_model(path: Path, model: str, observed: pd.DataFrame, chunksize: int) -> pd.DataFrame:
    frames = []
    obs = observed[["cell_type", "variant_id", "observed_effect", "is_snv"]]
    for chunk in prediction_reader(path, model, chunksize):
        joined = chunk.merge(obs, on=["cell_type", "variant_id"], how="inner")
        if joined.empty:
            continue
        for track_set, allowed in TRACK_SETS.items():
            sub = joined[joined["modality"].isin(allowed)].copy()
            if sub.empty:
                continue
            agg = (
                sub.groupby(["cell_type", "variant_id", "observed_effect", "is_snv"], dropna=False)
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
        out.groupby(["cell_type", "variant_id", "observed_effect", "is_snv", "model", "track_set"], dropna=False)
        .agg(predicted_effect=("predicted_effect", "mean"), n_tracks=("n_tracks", "sum"))
        .reset_index()
    )
    return out


def corr(x: pd.Series, y: pd.Series, method: str) -> float:
    tmp = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(tmp) < 3:
        return float("nan")
    return float(tmp["x"].corr(tmp["y"], method=method))


def summarize_scope(scores: pd.DataFrame, snv_only: bool, by_cell: bool) -> pd.DataFrame:
    sub = scores[scores["is_snv"]].copy() if snv_only else scores.copy()
    group_cols = ["cell_type", "model", "track_set"] if by_cell else ["model", "track_set"]
    rows = []
    for key, g in sub.groupby(group_cols, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = {
            "source_table": "siraj",
            "cell_type": key[0] if by_cell else "pooled",
            "model": key[-2],
            "track_set": key[-1],
            "snv_only": snv_only,
            "n_variants": int(g["variant_id"].nunique()),
            "mean_n_tracks_per_variant": float(g["n_tracks"].mean()),
            "pearson_r": corr(g["predicted_effect"], g["observed_effect"], "pearson"),
            "spearman_r": corr(g["predicted_effect"], g["observed_effect"], "spearman"),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for snv_only in [True, False]:
        frames.append(summarize_scope(scores, snv_only, by_cell=False))
        frames.append(summarize_scope(scores, snv_only, by_cell=True))
    return pd.concat(frames, ignore_index=True).sort_values(["snv_only", "cell_type", "model", "track_set"])


def plot_grouped(summary: pd.DataFrame, outdir: Path, tag: str, snv_only: bool, by_cell: bool) -> None:
    sub = summary[summary["snv_only"].eq(snv_only)].copy()
    cells = [c for c in CELL_ORDER if c in set(sub["cell_type"])] if by_cell else ["pooled"]
    sub = sub[sub["cell_type"].isin(cells)]

    fig, axes = plt.subplots(len(cells), 1, figsize=(10.5, 3.1 * len(cells)), squeeze=False)
    width = 0.78 / len(TRACK_ORDER)
    offsets = (np.arange(len(TRACK_ORDER)) - (len(TRACK_ORDER) - 1) / 2) * width
    for ax, cell in zip(axes[:, 0], cells):
        cell_sub = sub[sub["cell_type"].eq(cell)]
        models = [m for m in MODEL_ORDER if m in set(cell_sub["model"])]
        x = np.arange(len(models))
        for i, track_set in enumerate(TRACK_ORDER):
            vals = []
            for model in models:
                hit = cell_sub[cell_sub["model"].eq(model) & cell_sub["track_set"].eq(track_set)]
                vals.append(np.nan if hit.empty else float(hit["spearman_r"].iloc[0]))
            ax.bar(
                x + offsets[i],
                vals,
                width=width,
                label=track_set,
                color=TRACK_COLORS[track_set],
                edgecolor="#222222",
                linewidth=0.35,
            )
        ax.axhline(0, color="#222222", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in models])
        ax.set_ylabel("Spearman R")
        ax.set_title(cell if by_cell else "Pooled across cell types", loc="left", fontsize=11)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, ncol=3, fontsize=8, loc="upper right")
    suffix = "SNVs only" if snv_only else "all model-available variants"
    title = "Siraj full single-variant MPRA benchmark"
    if by_cell:
        title += f" by cell type ({suffix})"
    else:
        title += f": pooled ({suffix})"
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    stem = f"{tag}_{'by_cell' if by_cell else 'pooled'}_{'snv_only' if snv_only else 'all_available'}_grouped_spearman"
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{stem}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_best(summary: pd.DataFrame, outdir: Path, tag: str, snv_only: bool, by_cell: bool) -> None:
    sub = summary[summary["snv_only"].eq(snv_only)].copy()
    if by_cell:
        sub = sub[sub["cell_type"].isin(CELL_ORDER)].copy()
        best = (
            sub.sort_values(["cell_type", "model", "spearman_r"], ascending=[True, True, False])
            .groupby(["cell_type", "model"], as_index=False)
            .first()
        )
        mat = pd.DataFrame(index=CELL_ORDER, columns=[MODEL_LABELS[m] for m in MODEL_ORDER], dtype=float)
        labels = pd.DataFrame(index=CELL_ORDER, columns=[MODEL_LABELS[m] for m in MODEL_ORDER], dtype=object)
        for row in best.itertuples(index=False):
            col = MODEL_LABELS[row.model]
            mat.loc[row.cell_type, col] = row.spearman_r
            labels.loc[row.cell_type, col] = row.track_set
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        im = ax.imshow(mat.to_numpy(dtype=float), aspect="auto", cmap="RdBu_r", vmin=-0.12, vmax=0.12)
        ax.set_xticks(np.arange(mat.shape[1]))
        ax.set_xticklabels(mat.columns, rotation=30, ha="right")
        ax.set_yticks(np.arange(mat.shape[0]))
        ax.set_yticklabels(mat.index)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat.iloc[i, j]
                if pd.notna(val):
                    ax.text(j, i, f"{val:.2f}\n{labels.iloc[i, j]}", ha="center", va="center", fontsize=7)
        ax.set_title("Best track set per model and cell type")
        cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
        cbar.set_label("Spearman R")
        fig.tight_layout()
        stem = f"{tag}_by_cell_{'snv_only' if snv_only else 'all_available'}_best_by_model"
    else:
        sub = sub[sub["cell_type"].eq("pooled")].copy()
        best = sub.sort_values("spearman_r", ascending=False).groupby("model", as_index=False).first()
        models = [m for m in MODEL_ORDER if m in set(best["model"])]
        vals = [float(best[best["model"].eq(m)]["spearman_r"].iloc[0]) for m in models]
        labels = [str(best[best["model"].eq(m)]["track_set"].iloc[0]) for m in models]
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        bars = ax.bar(
            np.arange(len(models)),
            vals,
            color=[MODEL_COLORS[m] for m in models],
            edgecolor="#222222",
            linewidth=0.5,
        )
        for bar, label in zip(bars, labels):
            y = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y + (0.01 if y >= 0 else -0.01),
                label,
                ha="center",
                va="bottom" if y >= 0 else "top",
                rotation=90,
                fontsize=8,
            )
        ax.axhline(0, color="#222222", linewidth=0.8)
        ax.set_xticks(np.arange(len(models)))
        ax.set_xticklabels([MODEL_LABELS[m] for m in models])
        ax.set_ylabel("Best Spearman R")
        suffix = "SNVs only" if snv_only else "all model-available variants"
        ax.set_title(f"Siraj full single-variant MPRA benchmark ({suffix})")
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)
        fig.tight_layout()
        stem = f"{tag}_pooled_{'snv_only' if snv_only else 'all_available'}_best_by_model"

    best.to_csv(outdir / f"{stem}.tsv", sep="\t", index=False)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{stem}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def write_readme(share_dir: Path) -> None:
    text = """# Siraj Full Single-Variant Prediction Minimal Share

This folder contains a minimal share package for the Siraj full single-variant MPRA prediction benchmark.

It includes final figures, plot-ready TSV files, compact processed score tables, and the Siraj hg38 input files used for the analysis. It does not include raw model prediction shards, raw model prediction long files, model repositories, or model weights.

## Contents

```text
figure_global/
  Global Siraj full single-variant benchmark figures.
  Includes pooled and by-cell-type views, all-available and SNV-only versions, plus best-by-model companion plots.

data/
  Plot-ready summary TSVs and processed variant-level score table.

input_files/
  Siraj hg38 single-variant MPRA input tables and model track manifests.

requirements.txt
  Minimal Python packages for re-plotting from the TSV files.
```

## Main Figures

Primary pooled figure:

```text
figure_global/siraj_full_single_variant_pooled_all_available_grouped_spearman.png
```

Primary by-cell-type figure:

```text
figure_global/siraj_full_single_variant_by_cell_all_available_grouped_spearman.png
```

SNV-only companion figures:

```text
figure_global/siraj_full_single_variant_pooled_snv_only_grouped_spearman.png
figure_global/siraj_full_single_variant_by_cell_snv_only_grouped_spearman.png
```

Best-track companion figures:

```text
figure_global/siraj_full_single_variant_pooled_all_available_best_by_model.png
figure_global/siraj_full_single_variant_pooled_snv_only_best_by_model.png
figure_global/siraj_full_single_variant_by_cell_all_available_best_by_model.png
figure_global/siraj_full_single_variant_by_cell_snv_only_best_by_model.png
```

PDF copies are included for each figure.

## What The Figure Shows

The figures compare model-predicted single-variant effects against Siraj MPRA measured allelic skew across five cell types:

```text
A549
HCT116
HepG2
K562
SK-N-SH
```

Each bar is one Spearman correlation:

```text
Spearman(predicted variant effect, observed MPRA log2Skew)
```

The observed value is:

```text
log2Skew
```

`log2Skew` is an allele-specific reporter imbalance measurement on a log2 scale. Conceptually, it asks whether one allele drives higher reporter signal than the other allele after accounting for barcode/readout structure. It is different from `log2FC_activity`, which measures total reporter activity/enhancer strength rather than allelic imbalance.

Rows were retained when:

```text
hg38_ref_check == match
log2Skew is non-missing
```

The pooled figures combine all cell types after keeping the cell-type-specific variant IDs separate. The by-cell-type figures compute correlations separately for each Siraj cell type.

## Models And Track Sets

Models:

```text
Enformer
Borzoi
AlphaGenome 16kb
```

Track sets:

```text
DNase
DNase+H3K
CAGE
RNA
DNase+H3K+CAGE
DNase+H3K+RNA
```

For each variant and cell type, model predictions were summarized as alternate-minus-reference effects. For each track set, all selected tracks in the relevant modalities were averaged to produce one predicted effect per variant. The predicted effects were then correlated with `log2Skew`.

In short:

```text
1. start from Siraj full single-variant MPRA rows
2. keep hg38 rows with matching reference alleles and non-missing log2Skew
3. construct cell-type-specific variant IDs from hg38 coordinates and alleles
4. score reference and alternate sequences with each model
5. compute alternate-minus-reference prediction effects
6. group output tracks into DNase/H3K/CAGE/RNA track sets
7. average tracks within each track set per variant
8. compute Pearson and Spearman correlations against log2Skew
9. plot Spearman R
```

## Data Files

Global plot data:

```text
data/siraj_full_single_variant_spearman_by_track_set.tsv
```

Important columns:

```text
source_table
cell_type
model
track_set
snv_only
n_variants
mean_n_tracks_per_variant
pearson_r
spearman_r
```

Processed variant score table:

```text
data/siraj_full_single_variant_variant_scores_by_track_set.tsv.gz
```

Important columns:

```text
cell_type
variant_id
observed_effect
is_snv
model
track_set
predicted_effect
n_tracks
```

Observed MPRA table used for plotting:

```text
data/siraj_full_single_variant_observed.tsv.gz
```

Best-by-model tables are also included:

```text
data/siraj_full_single_variant_pooled_all_available_best_by_model.tsv
data/siraj_full_single_variant_pooled_snv_only_best_by_model.tsv
data/siraj_full_single_variant_by_cell_all_available_best_by_model.tsv
data/siraj_full_single_variant_by_cell_snv_only_best_by_model.tsv
```

## Input Files

```text
input_files/siraj_single_variant_table.hg38.full.long.tsv.gz
input_files/siraj_supp_table4_mpra_result_summary.hg38.full.wide.tsv.gz
input_files/enformer_track_manifest.tsv
input_files/borzoi_track_manifest.tsv
input_files/alphagenome_pt_16kb_track_manifest.tsv
```

## Per-Gene Note

Unlike the Abell full single-variant table, the Siraj full single-variant table used here does not carry a full-table `geneID` or target-gene annotation for every variant. For that reason this share does not include an Abell-style per-gene single-variant heatmap. The by-cell-type figures are the main stratified Siraj view.

## Re-Plotting

The files in `data/` are sufficient to recreate the reported figures. Minimal packages:

```text
pandas
matplotlib
numpy
```
"""
    (share_dir / "README.md").write_text(text)


def make_share(args: argparse.Namespace, outdir: Path) -> None:
    share_dir = Path(args.share_dir)
    fig_dir = share_dir / "figure_global"
    data_dir = share_dir / "data"
    input_dir = share_dir / "input_files"
    for d in [fig_dir, data_dir, input_dir]:
        d.mkdir(parents=True, exist_ok=True)

    for file in outdir.glob(f"{args.tag}_*.png"):
        copy_if_exists(file, fig_dir / file.name)
    for file in outdir.glob(f"{args.tag}_*.pdf"):
        copy_if_exists(file, fig_dir / file.name)
    for file in outdir.glob(f"{args.tag}_*.tsv"):
        copy_if_exists(file, data_dir / file.name)
    for file in outdir.glob(f"{args.tag}_*.tsv.gz"):
        copy_if_exists(file, data_dir / file.name)

    copy_if_exists(Path(args.observed), input_dir / "siraj_single_variant_table.hg38.full.long.tsv.gz")
    copy_if_exists(
        PROJECT_DIR / "share/siraj_mpra_hg38_full/siraj_supp_table4_mpra_result_summary.hg38.full.wide.tsv.gz",
        input_dir / "siraj_supp_table4_mpra_result_summary.hg38.full.wide.tsv.gz",
    )
    copy_if_exists(PROJECT_DIR / "siraj_full_predictions_merged/enformer/track_manifest.tsv", input_dir / "enformer_track_manifest.tsv")
    copy_if_exists(PROJECT_DIR / "siraj_full_predictions_merged/borzoi/track_manifest.tsv", input_dir / "borzoi_track_manifest.tsv")
    copy_if_exists(
        PROJECT_DIR / "siraj_full_predictions_merged/alphagenome_pt_16kb/track_manifest.tsv",
        input_dir / "alphagenome_pt_16kb_track_manifest.tsv",
    )
    (share_dir / "requirements.txt").write_text("pandas\nmatplotlib\nnumpy\n")
    write_readme(share_dir)


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    observed = load_observed(Path(args.observed))
    observed.to_csv(
        outdir / f"{args.tag}_observed.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )

    scores = pd.concat(
        [
            aggregate_model(Path(args.enformer), "enformer", observed, args.chunksize),
            aggregate_model(Path(args.borzoi), "borzoi", observed, args.chunksize),
            aggregate_model(Path(args.alphagenome), "alphagenome", observed, args.chunksize),
        ],
        ignore_index=True,
    )
    scores.to_csv(
        outdir / f"{args.tag}_variant_scores_by_track_set.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    summary = summarize(scores)
    summary.to_csv(outdir / f"{args.tag}_spearman_by_track_set.tsv", sep="\t", index=False)

    for snv_only in [True, False]:
        plot_grouped(summary, outdir, args.tag, snv_only, by_cell=False)
        plot_grouped(summary, outdir, args.tag, snv_only, by_cell=True)
        plot_best(summary, outdir, args.tag, snv_only, by_cell=False)
        plot_best(summary, outdir, args.tag, snv_only, by_cell=True)

    if args.make_share:
        make_share(args, outdir)

    print(f"observed_rows={len(observed)}")
    print(f"observed_snv_rows={int(observed['is_snv'].sum())}")
    print(f"variant_score_rows={len(scores)}")
    print(f"summary_rows={len(summary)}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
