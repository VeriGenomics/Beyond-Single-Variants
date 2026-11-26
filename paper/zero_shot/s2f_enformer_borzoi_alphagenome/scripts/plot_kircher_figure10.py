#!/usr/bin/env python3
"""Plot Kircher MPRA benchmark Spearman correlations."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", "."))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROMOTERS = ["F9", "LDLR", "GP1BA", "HBB", "HBG1", "PKLR", "HNF4A", "MSMB", "TERT"]
ENHANCERS = ["SORT1", "MYCrs6983267", "ZFAND3", "IRF6", "IRF4"]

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
    ("nt", "sequence-only", "#f58518", ""),
    ("evo2", "sequence-only", "#54a24b", ""),
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--enformer",
        default=str(PROJECT_ROOT / "kircher_figure10_predictions/enformer_4kb.spearman_by_element.tsv"),
    )
    ap.add_argument(
        "--borzoi",
        default=str(PROJECT_ROOT / "kircher_figure10_predictions/borzoi_rep0_4kb.spearman_by_element.tsv"),
    )
    ap.add_argument("--alphagenome", default="")
    ap.add_argument(
        "--outdir",
        default=str(PROJECT_ROOT / "kircher_figure10_predictions/plots"),
    )
    ap.add_argument("--tag", default="rep0")
    ap.add_argument("--borzoi_label", default="Borzoi rep0")
    ap.add_argument("--alphagenome_label", default="AlphaGenome")
    ap.add_argument(
        "--note",
        default="Scores use SNVs only. DNase/H3K are 4 kb centered windows; Borzoi RNA uses target-gene exon logSED.",
    )
    return ap.parse_args()


def load_results(args: argparse.Namespace) -> pd.DataFrame:
    frames = [pd.read_csv(args.enformer, sep="\t"), pd.read_csv(args.borzoi, sep="\t")]
    if args.alphagenome:
        frames.append(pd.read_csv(args.alphagenome, sep="\t"))
    df = pd.concat(frames, ignore_index=True)
    df["model_label"] = (
        df["model"]
        .map({"enformer": "Enformer", "alphagenome": args.alphagenome_label, "borzoi": args.borzoi_label})
        .fillna(df["model"])
    )
    return df


def value_lookup(df: pd.DataFrame, model: str, element: str, track_set: str) -> float:
    sub = df[(df["model"] == model) & (df["element"] == element) & (df["track_set"] == track_set)]
    if sub.empty:
        return np.nan
    return float(sub["spearman_r"].iloc[0])


def plot_grouped(
    df: pd.DataFrame,
    outdir: Path,
    tag: str,
    borzoi_label: str,
    note: str,
    abs_values: bool = False,
) -> None:
    active_series = [series for series in BAR_SERIES if series[0] in set(df["model"])]
    has_many_bars = len(active_series) > 8
    if abs_values:
        finite = df["spearman_r"].abs().replace([np.inf, -np.inf], np.nan).dropna()
        y_top = max(0.1, float(finite.max()) * 1.15) if not finite.empty else 0.72
        ylim = (0.0, y_top)
    else:
        ylim = (-0.4, 0.72)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(24 if has_many_bars else 18, 9.0 if has_many_bars else 8.5),
        sharey=True,
        gridspec_kw={"height_ratios": [1.15, 0.85], "hspace": 0.42 if has_many_bars else 0.38},
    )
    panels = [(axes[0], "Promoters", PROMOTERS), (axes[1], "Enhancers", ENHANCERS)]
    element_spacing = 1.45 if has_many_bars else 1.0
    group_width = 0.82 if has_many_bars else 0.92
    bar_width = group_width / max(1, len(active_series))
    offsets = (np.arange(len(active_series)) - (len(active_series) - 1) / 2) * bar_width

    for ax, title, elements in panels:
        x = np.arange(len(elements)) * element_spacing
        for i, (model, track_set, color, hatch) in enumerate(active_series):
            y = [value_lookup(df, model, element, track_set) for element in elements]
            if abs_values:
                y = [abs(v) if pd.notna(v) else v for v in y]
            model_label = df.loc[df["model"].eq(model), "model_label"].iloc[0]
            label = f"{model_label}: {track_set}"
            ax.bar(
                x + offsets[i],
                y,
                width=bar_width,
                color=color,
                hatch=hatch,
                edgecolor="#1d1d1d",
                linewidth=0.35,
                label=label,
            )
        ax.axhline(0, color="#222222", linewidth=0.8)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(elements, rotation=0, fontsize=10)
        ax.set_xlim(x[0] - element_spacing * 0.62, x[-1] + element_spacing * 0.62)
        ax.set_ylabel("|Spearman R|" if abs_values else "Spearman R")
        ax.set_ylim(ylim)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4 if has_many_bars else 6,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 1.06 if has_many_bars else 1.03),
    )
    model_names = " vs ".join(df.drop_duplicates("model")["model_label"].tolist())
    fig.suptitle(f"Kircher MPRA saturation mutagenesis benchmark: {model_names}", y=1.13 if has_many_bars else 1.085, fontsize=14)
    fig.text(
        0.5,
        0.015,
        note,
        ha="center",
        fontsize=9,
        color="#444444",
    )
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"kircher_figure10_{tag}_4kb_grouped.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_best(df: pd.DataFrame, outdir: Path, tag: str, borzoi_label: str) -> None:
    keep_sets = ["DNase", "DNase+H3K", "CAGE", "DNase+H3K+CAGE", "RNA", "DNase+H3K+RNA"]
    sub = df[df["track_set"].isin(keep_sets)].copy()
    best = (
        sub.sort_values("spearman_r", ascending=False)
        .groupby(["element_type", "element", "model"], as_index=False)
        .first()
    )
    best.to_csv(outdir / f"kircher_figure10_{tag}_best_by_model.tsv", sep="\t", index=False)

    panels = [("promoter", PROMOTERS), ("enhancer", ENHANCERS)]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.2), sharey=True, gridspec_kw={"hspace": 0.36})
    colors = {"enformer": "#38a854", "alphagenome": "#a855f7", "borzoi": "#2f63b7"}
    models = [model for model in ["enformer", "alphagenome", "borzoi"] if model in set(df["model"])]
    width = 0.78 / max(1, len(models))
    finite_best = best["spearman_r"].replace([np.inf, -np.inf], np.nan).dropna()
    y_max = max(0.72, float(finite_best.max()) + 0.16) if not finite_best.empty else 0.72
    for ax, (etype, elements) in zip(axes, panels):
        x = np.arange(len(elements))
        for j, model in enumerate(models):
            vals = []
            labels = []
            for element in elements:
                row = best[(best["element"] == element) & (best["model"] == model)]
                vals.append(float(row["spearman_r"].iloc[0]) if not row.empty else np.nan)
                labels.append(str(row["track_set"].iloc[0]) if not row.empty else "")
            bars = ax.bar(
                x + (j - (len(models) - 1) / 2) * width,
                vals,
                width=width,
                color=colors[model],
                edgecolor="#1d1d1d",
                linewidth=0.4,
                label=df.loc[df["model"].eq(model), "model_label"].iloc[0],
            )
            for bar, track_label in zip(bars, labels):
                if not np.isfinite(bar.get_height()):
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.018,
                    track_label.replace("DNase+", "D+").replace("+CAGE", "+C").replace("+RNA", "+R"),
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )
        ax.axhline(0, color="#222222", linewidth=0.8)
        ax.set_title(etype.capitalize() + "s", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(elements)
        ax.set_ylabel("Best Spearman R")
        ax.set_ylim(-0.15, y_max)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.82))
    fig.suptitle("Best track-set per model and Kircher element", fontsize=14)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"kircher_figure10_{tag}_4kb_best_by_model.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = load_results(args)
    df.to_csv(outdir / f"kircher_figure10_{args.tag}_combined_spearman.tsv", sep="\t", index=False)
    plot_grouped(df, outdir, args.tag, args.borzoi_label, args.note)
    plot_best(df, outdir, args.tag, args.borzoi_label)
    print(f"wrote={outdir / f'kircher_figure10_{args.tag}_combined_spearman.tsv'}")
    print(f"wrote={outdir / f'kircher_figure10_{args.tag}_4kb_grouped.png'}")
    print(f"wrote={outdir / f'kircher_figure10_{args.tag}_4kb_best_by_model.png'}")


if __name__ == "__main__":
    main()
