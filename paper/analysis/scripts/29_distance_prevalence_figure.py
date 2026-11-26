#!/usr/bin/env python
"""Supplementary figure: does pair-distance predict epistasis-positive
prevalence, and does that differ between Siraj and Abell?

Pure visualization of already-computed results -- no new analysis. Reads
tables/pairwise_distance_diagnostic_{summary,bins}.tsv (written by
28_pairwise_baselines.py's distance_diagnostics(), computed on each
dataset's full pre-matching candidate population). Adds only a standard
display convention on top of those already-computed per-bin prevalences:
Wilson 95% CIs and an n-weighted overall-prevalence reference line.

Panel A: Siraj -- prevalence drops with distance (closer pairs more likely
called epistatic), consistent with the diagnostic's significant negative
spearman (rho=-0.055, p=4.6e-8, n=9,978).
Panel B: Abell -- essentially flat (spearman=0.007, p=0.74, n=2,038) --
same y-axis limits as Siraj, so the (lack of) trend is directly comparable.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import OUT, TABLES, ensure_dirs

DATASET_LABELS = {"siraj": "A   Siraj", "abell": "B   Abell"}
PANEL_ORDER = ["siraj", "abell"]

CAPTION = (
    "Siraj: distance predicts binary epistasis status (closer pairs more likely epistatic) but not |ε| "
    "(see tables/pairwise_distance_diagnostic_summary.tsv). Abell: essentially flat -- full pre-matching "
    "population (N=2,038), not to be confused with the noisier N=190 classification subset."
)


def wilson_ci(k: np.ndarray, n: np.ndarray, z: float = 1.959963984540054):
    phat = k / n
    denom = 1 + z ** 2 / n
    center = phat + z ** 2 / (2 * n)
    margin = z * np.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2))
    lo = np.clip((center - margin) / denom, 0, 1)
    hi = np.clip((center + margin) / denom, 0, 1)
    return lo, hi


def main() -> None:
    ensure_dirs()
    bins = pd.read_csv(TABLES / "pairwise_distance_diagnostic_bins.tsv", sep="\t")

    y_max = 0.0
    per_dataset = {}
    for dataset in PANEL_ORDER:
        d = bins[bins["dataset"] == dataset].reset_index(drop=True)
        k = (d["prevalence"] * d["n"]).round().to_numpy()
        n = d["n"].to_numpy()
        lo, hi = wilson_ci(k, n)
        overall = np.average(d["prevalence"], weights=n)
        per_dataset[dataset] = (d, lo, hi, overall)
        y_max = max(y_max, hi.max())

    y_max *= 1.2

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for ax, dataset in zip(axes, PANEL_ORDER):
        d, lo, hi, overall = per_dataset[dataset]
        x = np.arange(len(d))
        yerr = np.vstack([d["prevalence"] - lo, hi - d["prevalence"]])
        ax.errorbar(
            x, d["prevalence"], yerr=yerr, fmt="o", color="#333333", ecolor="#888888",
            elinewidth=1.6, capsize=4, markersize=7, zorder=3,
        )
        ax.axhline(overall, color="#B22222", lw=1.4, ls=(0, (4, 2)), zorder=1,
                   label=f"Overall prevalence ({overall:.3f})")
        for xi, row in zip(x, d.itertuples()):
            ax.annotate(f"n={row.n}", (xi + 0.18, row.prevalence), ha="left", va="center", fontsize=9, color="#555555")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{row.dist_min:.0f}-{row.dist_max:.0f} bp" for row in d.itertuples()], fontsize=11)
        ax.set_xlabel("Pair distance bin", fontsize=13)
        ax.set_title(DATASET_LABELS[dataset], loc="left", fontweight="bold", fontsize=15)
        ax.set_ylim(0, y_max)
        ax.legend(loc="upper right", frameon=False, fontsize=10)
        ax.tick_params(labelsize=11)

    axes[0].set_ylabel("Epistasis-positive prevalence", fontsize=13)
    fig.suptitle("Pair distance vs. epistasis prevalence", fontsize=16, y=1.02)
    fig.text(0.5, -0.03, CAPTION, ha="center", va="top", fontsize=10, style="italic", color="#444444", wrap=True)

    fig.tight_layout()
    out_dir = OUT / "pairwise" / "cross_dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    outfile = out_dir / "pairwise_distance_epistasis_prevalence"
    fig.savefig(outfile.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(outfile.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"Wrote {outfile.with_suffix('.png')}")


if __name__ == "__main__":
    main()
