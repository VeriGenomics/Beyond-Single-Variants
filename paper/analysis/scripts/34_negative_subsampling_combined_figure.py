#!/usr/bin/env python
"""Figure E1: detection metrics vs negative-subsampling fraction, Siraj and
Abell in one figure (rows = dataset, columns = AP / AUROC). Plots the table
written by 19_epistasis_pr_negative_subsampling.py (canonical pair sets,
zero-shot, mean and 95% interval over 50 draws per fraction)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import COLORS, MODEL_LABELS, MODEL_ORDER, OUT, TABLES

DATASETS = [("siraj", "Siraj"), ("abell", "Abell")]


def main() -> None:
    df = pd.read_csv(TABLES / "epistasis_pr_negative_subsampling.tsv", sep="\t")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), sharex=True)
    letters = iter("ABCD")
    for r, (ds, label) in enumerate(DATASETS):
        sub = df[df["dataset"] == ds]
        full = sub[sub["neg_subsample_frac"] == 1.0].iloc[0]
        n_pos = int(round(full["mean_n"] * full["mean_prevalence"]))
        for c, (metric, lo, hi, ylabel) in enumerate([
            ("mean_ap", "ap_lo", "ap_hi", "Average precision"),
            ("mean_auroc", "auroc_lo", "auroc_hi", "AUROC"),
        ]):
            ax = axes[r, c]
            for model in MODEL_ORDER:
                sm = sub[sub["model"] == model].sort_values("neg_subsample_frac")
                x = sm["neg_subsample_frac"] * 100
                ax.plot(x, sm[metric], marker="o", lw=2, ms=5, color=COLORS[model], label=MODEL_LABELS[model])
                ax.fill_between(x, sm[lo], sm[hi], color=COLORS[model], alpha=0.12, linewidth=0)
            if metric == "mean_ap":
                prev = sub[sub["model"] == MODEL_ORDER[0]].sort_values("neg_subsample_frac")
                ax.plot(prev["neg_subsample_frac"] * 100, prev["mean_prevalence"], color="#333333", lw=1.4,
                        ls=(0, (4, 2)), label="No-information (prevalence)")
                ax.set_ylim(0, 1)
            else:
                ax.axhline(0.5, color="#333333", lw=1.4, ls=(0, (4, 2)), label="Chance (AUROC=0.5)")
                ax.set_ylim(0.35, 0.75)
            ax.set_xscale("log")
            ax.set_xticks([1, 5, 10, 25, 50, 100])
            ax.set_xticklabels(["1", "5", "10", "25", "50", "100"])
            ax.minorticks_off()
            ax.set_ylabel(ylabel, fontsize=14)
            ax.tick_params(labelsize=12)
            ax.grid(color="#e5e5e5", lw=0.7)
            ax.set_title(f"{next(letters)}   {label} (N={int(full['mean_n']):,} pairs, {n_pos} positives)",
                         loc="left", fontsize=14, fontweight="bold")
            if r == 1:
                ax.set_xlabel("% of negatives retained", fontsize=14)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[0, 1].get_legend_handles_labels()
    handles.append(h2[-1]); labels.append(l2[-1])
    fig.legend(handles, labels, loc="upper center", ncol=7, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT / "pairwise" / "cross_dataset" / "epistasis_negative_subsampling_combined"
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Wrote {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
