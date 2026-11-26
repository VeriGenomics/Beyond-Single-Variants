#!/usr/bin/env python
"""Figure F1: interaction magnitude vs inter-variant distance.

Canonical pair sets (tables/common_sets/), one value per coordinate pair
(Siraj cell-type rows collapsed by max |.|, as in T3). Measured |epsilon|
(Abell official; Siraj official where available, activity-recoded otherwise)
and zero-shot |I_model| (modality-balanced for track models, as in Figures 1
and 3) per distance quintile. Each curve is divided by its own overall median
so trends are comparable across models with different scales. Bootstrap 95%
CIs over pairs within each bin.

Also reports (tables/distance_magnitude_stats.tsv):
- Spearman(distance, |x|) for measured and each model's score
- On the T2 populations: raw Spearman(epsilon, I_model) vs partial Spearman
  controlling for distance.
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from common import COLORS, MODEL_LABELS, MODEL_ORDER, OUT, TABLES

spec = importlib.util.spec_from_file_location("fig3", SCRIPT_DIR / "22_combined_pairwise_scatter.py")
m22 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m22)

N_BOOT = 1000
RNG = np.random.default_rng(13)


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def pair_level(dataset):
    zs = m22.zero_shot_pair_scores(dataset)
    zs["abs_eps"] = zs["I_exp_fallback"].abs()
    agg = {"distance": "first", "abs_eps": "max", "is_nonadditive": "max"}
    for m in MODEL_ORDER:
        zs[f"abs_{m}"] = zs[f"I_{m}"].abs()
        agg[f"abs_{m}"] = "max"
    return zs, zs.groupby("pkey").agg(agg).reset_index()


def binned(df, col, bins):
    overall = df[col].median()
    rows = []
    for lo, hi in bins:
        v = df.loc[(df["distance"] >= lo) & (df["distance"] <= hi), col].to_numpy()
        boot = [np.median(RNG.choice(v, len(v))) for _ in range(N_BOOT)]
        rows.append((np.median(v) / overall, np.percentile(boot, 2.5) / overall, np.percentile(boot, 97.5) / overall))
    return np.array(rows)


def main():
    stats_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=False)
    for ax, (dataset, label) in zip(axes, [("siraj", "Siraj"), ("abell", "Abell")]):
        rows, pairs = pair_level(dataset)
        q = pd.qcut(pairs["distance"], 5, duplicates="drop")
        bins = [(int(pairs.loc[q == c, "distance"].min()), int(pairs.loc[q == c, "distance"].max())) for c in q.cat.categories]
        x = np.arange(len(bins))
        series = [("abs_eps", "Measured |ε|", "black", 3.0)] + [(f"abs_{m}", MODEL_LABELS[m], COLORS[m], 1.8) for m in MODEL_ORDER]
        for col, name, color, lw in series:
            b = binned(pairs, col, bins)
            ax.plot(x, b[:, 0], marker="o", color=color, lw=lw, label=name, zorder=3 if col == "abs_eps" else 2)
            ax.fill_between(x, b[:, 1], b[:, 2], color=color, alpha=0.10, linewidth=0)
            r, p = spearmanr(pairs["distance"], pairs[col])
            stats_rows.append({"dataset": dataset, "quantity": name, "n_pairs": len(pairs),
                               "spearman_distance_vs_abs": r, "p": p})
        ax.axhline(1, color="#999999", lw=0.8, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lo}-{hi} bp" for lo, hi in bins], fontsize=11)
        ax.set_xlabel("Inter-variant distance (quintile)", fontsize=13)
        ax.set_ylabel("Median |value| / overall median", fontsize=13)
        ax.set_title(f"{'A' if dataset == 'siraj' else 'B'}   {label} ({len(pairs):,} pairs)", loc="left", fontsize=14, fontweight="bold")
        ax.tick_params(labelsize=11)
        ax.grid(color="#eeeeee", lw=0.7)

        # raw vs distance-controlled interaction skill on the T2 population
        t2 = rows[rows["is_nonadditive"] & rows["I_exp_official"].notna()] if dataset == "siraj" else rows
        for m in MODEL_ORDER:
            stats_rows.append({"dataset": dataset, "quantity": f"T2 {MODEL_LABELS[m]}", "n_pairs": len(t2),
                               "raw_spearman_eps_vs_model": float(spearmanr(t2["I_exp_fallback"], t2[f"I_{m}"])[0]),
                               "partial_spearman_given_distance": partial_spearman(t2["I_exp_fallback"], t2[f"I_{m}"], t2["distance"])})
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = OUT / "pairwise" / "cross_dataset" / "interaction_magnitude_vs_distance"
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    st = pd.DataFrame(stats_rows)
    st.to_csv(TABLES / "distance_magnitude_stats.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 200):
        print(st.round(4).to_string(index=False))
    print(f"Wrote {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
