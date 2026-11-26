#!/usr/bin/env python
"""Sensitivity check: how much does subsampling the negative class change the
non-additive pair detection (T3) PR curves (Figure E3)?

Both datasets have very few positives (label_epistatic==True): Abell 19/2038
(0.93%, the official non-additive count; see common.py's
load_pair_ground_truth invariant check), Siraj 178/9988 (1.8%) before the
common-set restriction. Subsampling
the negative class raises positive prevalence and therefore mechanically
raises Average Precision (AP is a prevalence-sensitive metric -- a random
classifier's AP equals the prevalence itself), even with no change in a
model's actual ranking ability. AUROC is much closer to prevalence-invariant,
so it is reported alongside AP as the control: if AP rises sharply with
subsampling while AUROC stays flat, that confirms the AP change is the
prevalence artifact, not a real gain from removing "easy" negatives.

Common candidate population
---------------------------
Previously each model's y/score pair was built independently
(`df[f"I_{{model}}"].dropna()` per model), so different models swept over
different candidate pools -- the same fairness issue already fixed in
23_combined_epistasis_pr.py. Now every model is restricted to the
intersection every model has a non-null `I_<model>` score for (identical
population feeding into every fraction of the sweep), matching
23_combined_epistasis_pr.py's own zero-shot candidate-matching convention.

Two outputs per dataset:
- `{dataset}_epistasis_PR_negative_subsampling.png`: small multiples of the
  actual PR curve (one panel per negative-retention fraction: 100%, 50%, 25%,
  10%, 5%, 1%), a single representative random draw per fraction (fixed
  seed) -- shows how the curve shape itself shifts.
- `{dataset}_epistasis_PR_negative_subsampling_summary.png`: AP and AUROC vs.
  negative-retention fraction, mean +/- 95% interval over 50 repeated random
  draws per fraction -- the statistically robust view, and the one that
  actually separates a real effect from the prevalence artifact.

Dataset is tiny (2,038 / 9,988 rows), safe to run directly, no Slurm needed.
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from common_sets import pair_keys, pair_row_keys
from common import DATASET_LABELS, MODEL_LABELS, MODEL_ORDER, OUT, TABLES, COLORS, ensure_dirs, load_pair_interactions, save_fig

FRACTIONS = [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]
N_REPEATS = 50
SEED = 13


def subsample_once(y: np.ndarray, s: np.ndarray, frac: float, rng: np.random.Generator):
    pos_idx = np.flatnonzero(y)
    neg_idx = np.flatnonzero(~y)
    n_keep = max(1, int(round(len(neg_idx) * frac)))
    n_keep = min(n_keep, len(neg_idx))
    keep_neg = rng.choice(neg_idx, size=n_keep, replace=False)
    idx = np.concatenate([pos_idx, keep_neg])
    return y[idx], s[idx]


def plot_pr_small_multiples(dataset: str, data: dict) -> None:
    fig, axes = plt.subplots(1, len(FRACTIONS), figsize=(3.1 * len(FRACTIONS), 3.4), sharey=True)
    rng = np.random.default_rng(SEED)
    for ax, frac in zip(axes, FRACTIONS):
        for model in MODEL_ORDER:
            y, s = data[model]
            yy, ss = subsample_once(y, s, frac, rng)
            if yy.sum() == 0 or yy.sum() == len(yy):
                continue
            precision, recall, _ = precision_recall_curve(yy, ss)
            ap = average_precision_score(yy, ss)
            ax.plot(recall, precision, lw=1.2, color=COLORS[model], label=f"{MODEL_LABELS[model]} AP={ap:.3f}")
        ax.set_title(f"{int(frac * 100)}% of negatives kept", fontsize=9)
        ax.set_xlabel("Recall", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(frameon=False, fontsize=5.5, loc="upper right")
    axes[0].set_ylabel("Precision", fontsize=9)
    fig.suptitle(
        f"{DATASET_LABELS[dataset]} epistasis PR curve, negative-subsampling sensitivity (one draw per panel, seed={SEED})",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_fig(fig, OUT / "pairwise" / dataset / f"{dataset}_epistasis_PR_negative_subsampling")
    plt.close(fig)


def summarize_repeats(dataset: str, data: dict) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        y, s = data[model]
        rng = np.random.default_rng(SEED)
        for frac in FRACTIONS:
            aps, aurocs, prevs, ns = [], [], [], []
            for _ in range(N_REPEATS):
                yy, ss = subsample_once(y, s, frac, rng)
                if yy.sum() == 0 or yy.sum() == len(yy):
                    continue
                aps.append(average_precision_score(yy, ss))
                try:
                    aurocs.append(roc_auc_score(yy, ss))
                except Exception:
                    pass
                prevs.append(yy.mean())
                ns.append(len(yy))
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "neg_subsample_frac": frac,
                    "n_repeats": len(aps),
                    "mean_n": np.mean(ns) if ns else np.nan,
                    "mean_prevalence": np.mean(prevs) if prevs else np.nan,
                    "mean_ap": np.mean(aps) if aps else np.nan,
                    "ap_lo": np.percentile(aps, 2.5) if aps else np.nan,
                    "ap_hi": np.percentile(aps, 97.5) if aps else np.nan,
                    "mean_auroc": np.nanmean(aurocs) if aurocs else np.nan,
                    "auroc_lo": np.nanpercentile(aurocs, 2.5) if aurocs else np.nan,
                    "auroc_hi": np.nanpercentile(aurocs, 97.5) if aurocs else np.nan,
                }
            )
    return pd.DataFrame(rows)


def plot_summary(dataset: str, summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
    for ax, metric, lo, hi, ylabel in [
        (axes[0], "mean_ap", "ap_lo", "ap_hi", "Average Precision"),
        (axes[1], "mean_auroc", "auroc_lo", "auroc_hi", "AUROC"),
    ]:
        for model in MODEL_ORDER:
            sm = summary[summary["model"] == model].sort_values("neg_subsample_frac")
            ax.plot(sm["neg_subsample_frac"] * 100, sm[metric], marker="o", lw=1.4, color=COLORS[model], label=MODEL_LABELS[model])
            ax.fill_between(sm["neg_subsample_frac"] * 100, sm[lo], sm[hi], color=COLORS[model], alpha=0.15, linewidth=0)
        ax.set_xscale("log")
        ax.set_xlabel("% of negatives retained")
        ax.set_ylabel(ylabel)
        if metric == "mean_ap":
            ax.legend(frameon=False, fontsize=7)
    fig.suptitle(
        f"{DATASET_LABELS[dataset]} epistasis classification: negative-subsampling sensitivity\n"
        f"(mean ± 95% interval over {N_REPEATS} draws per fraction)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save_fig(fig, OUT / "pairwise" / dataset / f"{dataset}_epistasis_PR_negative_subsampling_summary")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    all_summaries = []
    for dataset in ["abell", "siraj"]:
        # Same candidate pool and unit as 23_combined_epistasis_pr.py: the
        # canonical pair set, one row per coordinate pair (Siraj cell-type rows
        # collapsed by max |score|).
        df, _, _ = load_pair_interactions(dataset, siraj_truth_mode="full_activity_recode")
        df["pkey"] = [tuple(sorted(t)) for t in zip(df["variant1"], df["variant2"])]
        if dataset == "siraj":
            row_keys = pair_row_keys(dataset)
            df = df[[(k, ct) in row_keys for k, ct in zip(df["pkey"], df["cell_type"])]]
        else:
            df = df[df["pkey"].isin(pair_keys(dataset))]
        agg = {"label_epistatic": "max"}
        for model in MODEL_ORDER:
            df[f"abs_{model}"] = df[f"I_{model}"].abs()
            agg[f"abs_{model}"] = "max"
        common = df.groupby("pkey").agg(agg)
        if len(common) != len(pair_keys(dataset)) or common.isna().any().any():
            raise ValueError(f"{dataset}: canonical pair set not fully covered")
        print(f"{dataset}: canonical pair set n={len(common)}, positives={int(common['label_epistatic'].sum())}")
        y_all = common["label_epistatic"].astype(bool)
        data = {}
        for model in MODEL_ORDER:
            data[model] = (y_all.to_numpy(), common[f"abs_{model}"].to_numpy())

        plot_pr_small_multiples(dataset, data)
        summary = summarize_repeats(dataset, data)
        plot_summary(dataset, summary)
        all_summaries.append(summary)
        print(f"{dataset}: wrote negative-subsampling PR plots to {OUT / 'pairwise' / dataset}")

    pd.concat(all_summaries, ignore_index=True).to_csv(
        TABLES / "epistasis_pr_negative_subsampling.tsv", sep="\t", index=False
    )


if __name__ == "__main__":
    main()
