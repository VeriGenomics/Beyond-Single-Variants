#!/usr/bin/env python
"""Supplementary figure: compact 4-panel summary comparing the 5 genomic
models against the distance-only baseline, across all 4 metrics already
computed by 28_pairwise_baselines.py (tables/pairwise_baseline_summary.tsv):

  continuous Spearman rho          (raw scores)
  continuous delta-RMSE vs. zero   (OOF-calibrated scores -- see
                                     28_pairwise_baselines.py's
                                     continuous_metrics for the calibration)
  classification AUROC             (untouched, from 23_combined_epistasis_pr.py)
  classification AUPR              (untouched, from 23_combined_epistasis_pr.py)

Pure visualization of already-computed results -- no new analysis. The
zero-interaction baseline is left out here (by construction it's flat/NaN
on every panel: rho undefined, delta-RMSE=0, AUROC=0.5, AUPR=prevalence --
already shown as the reference lines in the PR/ROC and prevalence figures).

Each panel groups bars by predictor (5 models + distance-only, consistent
order across all 4 panels), faceted within each predictor cluster by
dataset x readout.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baseline_lib import DISTANCE_KEY, DISTANCE_LABEL
from common import DATASET_LABELS, MODEL_LABELS, MODEL_ORDER, OUT, TABLES, ensure_dirs

PREDICTOR_ORDER = MODEL_ORDER + [DISTANCE_KEY]
PREDICTOR_LABELS = {**MODEL_LABELS, DISTANCE_KEY: DISTANCE_LABEL}

GROUPS = [("abell", "zero_shot"), ("abell", "linear_probe"), ("siraj", "zero_shot"), ("siraj", "linear_probe")]
GROUP_COLORS = {
    ("abell", "zero_shot"): "#1b9e77",
    ("abell", "linear_probe"): "#66c2a5",
    ("siraj", "zero_shot"): "#d95f02",
    ("siraj", "linear_probe"): "#fdae61",
}
READOUT_LABELS = {"zero_shot": "zero-shot", "linear_probe": "linear probing"}


def group_label(dataset: str, readout: str) -> str:
    return f"{DATASET_LABELS[dataset]}, {READOUT_LABELS[readout]}"


PANELS = [
    ("spearman", "Continuous Spearman ρ (raw scores)"),
    ("delta_rmse_vs_zero", "Continuous ΔRMSE vs. zero (OOF-calibrated)"),
    ("auroc", "Classification AUROC"),
    ("aupr", "Classification AUPR"),
]

CAPTION = (
    "AlphaGenome outperforms distance-only for continuous interaction prediction after fair OOF calibration "
    "(top-right). Distance-only is a meaningful classification baseline on Siraj (bottom row) but not on Abell, "
    "where it is near chance -- consistent with the full-population diagnostic in "
    "pairwise_distance_epistasis_prevalence.png, not the noisier small-sample classification subset alone."
)


def main() -> None:
    ensure_dirs()
    df = pd.read_csv(TABLES / "pairwise_baseline_summary.tsv", sep="\t")
    df = df[df["predictor"] != "zero"]

    n_pred = len(PREDICTOR_ORDER)
    n_group = len(GROUPS)
    bar_w = 0.8 / n_group
    x = np.arange(n_pred)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (metric, panel_title) in zip(axes.flat, PANELS):
        for gi, (dataset, readout) in enumerate(GROUPS):
            sub = df[(df["dataset"] == dataset) & (df["readout"] == readout)].set_index("predictor")
            vals = [sub.loc[p, metric] if p in sub.index else np.nan for p in PREDICTOR_ORDER]
            offset = (gi - (n_group - 1) / 2) * bar_w
            ax.bar(
                x + offset, vals, width=bar_w * 0.92, color=GROUP_COLORS[(dataset, readout)],
                label=group_label(dataset, readout) if metric == "spearman" else None,
            )
        if metric in ("auroc",):
            ax.axhline(0.5, color="#999999", lw=1.0, ls=(0, (3, 2)), zorder=0)
        if metric == "delta_rmse_vs_zero":
            ax.axhline(0.0, color="#999999", lw=1.0, ls=(0, (3, 2)), zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels([PREDICTOR_LABELS[p] for p in PREDICTOR_ORDER], fontsize=11, rotation=20, ha="right")
        ax.set_title(panel_title, fontsize=13)
        ax.tick_params(labelsize=10)
        ax.axvline(n_pred - 1.5, color="#cccccc", lw=1.0, zorder=0)

    fig.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=11)
    fig.suptitle("Genomic models vs. distance-only baseline", fontsize=17, y=1.06)
    fig.text(0.5, -0.04, CAPTION, ha="center", va="top", fontsize=10, style="italic", color="#444444", wrap=True)

    fig.tight_layout()
    out_dir = OUT / "pairwise" / "cross_dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    outfile = out_dir / "pairwise_baseline_summary_figure"
    fig.savefig(outfile.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(outfile.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"Wrote {outfile.with_suffix('.png')}")


if __name__ == "__main__":
    main()
