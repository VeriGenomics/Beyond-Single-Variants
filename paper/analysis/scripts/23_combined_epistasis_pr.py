#!/usr/bin/env python
"""Epistasis-classification PR and ROC curves, one model-comparison figure per
(metric x readout x dataset) combination -- 8 individual panels, tiled by
compose_epistasis_grid.py into two composites (one per dataset):

  {pr,roc} x {zero_shot,linear_probe} x {abell,siraj}

Each panel overlays all 5 models (color always encodes model, consistent
with every other figure in this project) for one metric/readout/dataset, so
models are directly comparable within a single panel.

Positive class = each study's own official non-additivity call
(`label_epistatic`/`flag`). Score = |predicted interaction score|.

Both datasets have very few positives (Abell ~1%, Siraj zero-shot ~1.7%,
Siraj linear-probing ~6.8%), so raw PR curves are dominated by the negative
class and AP is mechanically tiny (AP's floor is the prevalence itself). This
script applies the same negative-subsampling sensitivity check as
19_epistasis_pr_negative_subsampling.py, but targets a fixed *positive
prevalence* (10%) after subsampling, rather than a fixed retention fraction
of negatives. AUROC (prevalence-insensitive) is reported alongside AP as the
control.

Common candidate population
---------------------------
Before this change, each model's candidate population (before the 10%-
prevalence subsampling) was whatever that model's own raw prediction file
happened to cover -- e.g. Siraj zero-shot: Enformer/Borzoi/AlphaGenome at
8,698 rows, NT/Evo2 at 9,988 (their extra 1,280 rows are indel-containing
pairs the joint-haplotype models can't score -- the same mechanism
documented throughout this project's pairwise/README.md). That meant models
were being scored on different, not-quite-comparable candidate pools before
subsampling ever happened.

Now every model in a given (dataset, readout) is restricted to the
intersection every model actually has a score for, *before* subsampling:
- Zero-shot: `load_pair_interactions` already returns one wide table with an
  `I_<model>` column per model, so the common row set is simply every row
  where all 5 `I_<model>` values are non-null (`common_zero_shot`) -- no
  separate join needed, and every model then scores literally the same rows
  (same `label_epistatic`, different `I_<model>` column).
- Linear-probing: each model's own `prediction_pair_unique.tsv.gz` file is
  read separately and joined on pair identity (`pkey`/`stable_pair_id`,
  matching 22_combined_pairwise_scatter.py's identical helpers) to find the
  cross-model intersection.
- Abell specifically is further pinned so its zero-shot rows are the exact
  same 1,783 pairs as its linear-probing common set (linear-probing's own
  1,783-pair intersection is a strict subset of zero-shot's independently-
  computed 1,793-row intersection, so this only trims 10 rows) -- this makes
  Abell's classification candidate pool identical to the 1,783 pairs used in
  every other Abell pairwise figure in this project (combined_Iexp_vs_Imodel,
  hierarchy_gap_two_panel).
- Siraj is NOT pinned the same way across readouts: zero-shot is one row per
  (pair, cell-type) (~8,698 rows after matching) while linear-probing is one
  row per unique coordinate pair (~2,167 after matching) -- a real
  granularity difference, not an inconsistency, so forcing them to the same
  row count would be wrong. Each readout is matched across models
  independently instead. (Also note: Siraj's continuous-scatter figures use
  a much smaller, positives-only 149-pair population -- that population has
  no negatives, so it cannot be reused here for classification; see
  pairwise/README.md.)

Zero-shot data: `common.py`'s `load_pair_interactions(dataset,
siraj_truth_mode="full_activity_recode")` -- this is the *full* candidate
population (unlike this project's other pairwise figures, which restrict
Siraj to its official-epsilon subset for the continuous scatter; that subset
has no negatives at all, so it cannot be used for classification -- same
choice `tables/epistasis_classification_performance.tsv` already documents).

Linear-probing data: the pair-transfer probe's own per-pair predictions,
`$PREDICTION_TABLES/pair_haplotype/linear_probing/
{dataset}/{model}/prediction_pair_unique.tsv.gz` -- unlike the scatter figure,
this uses *every* scored pair (not just the ones with a real measured
epsilon), since classification needs negatives too. NT/Evo2 layer selection
matches 22_combined_pairwise_scatter.py (best macro Spearman on
`task2_continuous`, applied here for consistency even though this is a
detection task).
"""
import os
import hashlib
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_lib import DISTANCE_COLOR, DISTANCE_KEY, DISTANCE_MF_LABEL as DISTANCE_LABEL, ZERO_KEY, distance_feature, load_variant_folds, oof_logistic, pair_distance, pair_fold
from common import COLORS, MODEL_LABELS, MODEL_ORDER, OUT, TABLES, ensure_dirs, load_pair_interactions
from common_sets import lp_pair_scores, pair_keys, pair_row_keys

LP_ROOT = Path(os.environ.get("PREDICTION_TABLES", Path(os.environ.get("PROJECT_ROOT", ".")) / "prediction_tables")) / \
    "pair_haplotype/linear_probing"
SWEPT_LAYER_MODELS = {"nt", "evo2"}
TARGET_PREVALENCE = 0.10
SEED = 13

DATASETS = ["abell", "siraj"]
DATASET_LABELS = {"abell": "Abell", "siraj": "Siraj"}
READOUTS = ["zero_shot", "linear_probe"]
READOUT_LABELS = {"zero_shot": "zero-shot", "linear_probe": "linear probing"}


def pkey(a: str, b: str) -> tuple:
    return tuple(sorted((a, b)))


def stable_pair_id(dataset: str, a: str, b: str) -> str:
    """Must match the linear-probing package's own hashed pair_id exactly (see
    22_combined_pairwise_scatter.py/25_hierarchy_gap_matched.py's identically
    -named helper) -- NT/Evo2's linear-probing tables key pairs by this hash
    instead of variant1/variant2 directly."""
    canonical = "||".join(sorted((a, b)))
    return f"{dataset}_pair_{hashlib.sha256(canonical.encode()).hexdigest()[:20]}"


def best_lp_layer(dataset: str, model: str) -> str:
    summary = pd.read_csv(LP_ROOT / dataset / model / "pair_summary.tsv", sep="\t")
    task2 = summary[summary["metric_block"] == "task2_continuous"]
    return task2.loc[task2["spearman"].idxmax(), "layer"]


def load_zeroshot_all_models(dataset: str) -> pd.DataFrame:
    df, _, _ = load_pair_interactions(dataset, siraj_truth_mode="full_activity_recode")
    return df


def load_lp_all_models(dataset: str, hash_map: dict) -> dict:
    """{model: df[variant1, variant2, flag, epsilon_pred]}, every model's own
    full scored candidate pool (before any cross-model matching)."""
    out = {}
    for model in MODEL_ORDER:
        df = pd.read_csv(LP_ROOT / dataset / model / "prediction_pair_unique.tsv.gz", sep="\t")
        if model in SWEPT_LAYER_MODELS:
            df = df[df["layer"] == best_lp_layer(dataset, model)]
            df = df.rename(columns={"epistasis_label": "flag"})
        if "variant1" not in df.columns:
            mapped = df["pair_id"].map(hash_map)
            df = df.assign(
                variant1=[m[0] if isinstance(m, tuple) else None for m in mapped],
                variant2=[m[1] if isinstance(m, tuple) else None for m in mapped],
            )
            df = df.dropna(subset=["variant1", "variant2"])
        df = df.dropna(subset=["epsilon_pred"])
        out[model] = df[["variant1", "variant2", "flag", "epsilon_pred"]]
    return out


def common_keys(dfs: dict) -> set:
    keysets = {m: set(pkey(a, b) for a, b in zip(d["variant1"], d["variant2"])) for m, d in dfs.items()}
    return set.intersection(*keysets.values())


def restrict_to_common(dfs: dict, common: set) -> dict:
    out = {}
    for m, d in dfs.items():
        keys = [pkey(a, b) for a, b in zip(d["variant1"], d["variant2"])]
        out[m] = d[[k in common for k in keys]]
    return out


def subsample_to_prevalence(y: np.ndarray, s: np.ndarray, target_prev: float, rng: np.random.Generator):
    pos_idx = np.flatnonzero(y)
    neg_idx = np.flatnonzero(~y)
    n_pos = len(pos_idx)
    n_neg_target = int(round(n_pos * (1 - target_prev) / target_prev))
    n_neg_keep = min(n_neg_target, len(neg_idx))
    keep_neg = rng.choice(neg_idx, size=n_neg_keep, replace=False)
    idx = np.concatenate([pos_idx, keep_neg])
    return y[idx], s[idx]


def compute_curve(y: np.ndarray, s: np.ndarray, already_subsampled: bool = False) -> dict:
    if already_subsampled:
        yy, ss = y, s
    else:
        rng = np.random.default_rng(SEED)
        yy, ss = subsample_to_prevalence(y, s, TARGET_PREVALENCE, rng)
    precision, recall, _ = precision_recall_curve(yy, ss)
    # sklearn appends a synthetic (recall=0, precision=1) sentinel with no
    # corresponding threshold; plotting it draws a spurious floating segment.
    precision, recall = precision[:-1], recall[:-1]
    fpr, tpr, _ = roc_curve(yy, ss)
    return {
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "tpr": tpr,
        "ap": average_precision_score(yy, ss),
        "auroc": roc_auc_score(yy, ss),
        "n": len(yy),
        "baseline": yy.mean(),
    }


def load_all_curves() -> dict:
    """{(dataset, readout): {model: curve_dict}}, every model within a given
    (dataset, readout) scored over the same matched candidate population."""
    out = {}
    for dataset in DATASETS:
        folds = load_variant_folds(dataset)
        zs_df = load_zeroshot_all_models(dataset)
        # Candidate pool = canonical pair set (tables/common_sets/), identical
        # for every model and both readouts.
        zs_common_df = zs_df.dropna(subset=[f"I_{m}" for m in MODEL_ORDER]).copy()
        zs_common_df["pkey"] = [pkey(a, b) for a, b in zip(zs_common_df["variant1"], zs_common_df["variant2"])]
        shared_keys = pair_keys(dataset)
        if dataset == "siraj":
            row_keys = pair_row_keys(dataset)
            zs_common_df = zs_common_df[[(k, ct) in row_keys for k, ct in zip(zs_common_df["pkey"], zs_common_df["cell_type"])]]
        else:
            zs_common_df = zs_common_df[zs_common_df["pkey"].isin(shared_keys)]
        if set(zs_common_df["pkey"]) != shared_keys:
            raise ValueError(f"{dataset}: canonical pair set not fully covered by every model")

        # Linear probe: track models cell-type-specific, NT/Evo2 cell-type
        # agnostic (single single-variant-selected layer); collapsed to one
        # score per pair with max |score| over set rows, like zero-shot.
        lp_by_model = {}
        for model in MODEL_ORDER:
            lp = lp_pair_scores(dataset, model)
            lp["abs_pred"] = lp["epsilon_pred"].abs()
            lp_by_model[model] = lp.groupby("pkey", as_index=False)["abs_pred"].max().rename(columns={"abs_pred": "epsilon_pred"})

        # Classification unit is one coordinate pair for both readouts.
        # Siraj zero-shot has repeated cell-type rows, so collapse them using
        # max absolute score (the natural "detected in any assayed context"
        # statistic).  Abell is already one row per pair.
        agg = {"variant1": "first", "variant2": "first", "distance": "first", "label_epistatic": "max"}
        for model in MODEL_ORDER:
            zs_common_df[f"abs_{model}"] = zs_common_df[f"I_{model}"].abs()
            agg[f"abs_{model}"] = "max"
        zs_pair = zs_common_df.groupby("pkey", as_index=False).agg(agg)

        # One fixed positive/negative ID manifest per dataset, reused by every
        # model and both readouts.
        label_by_key = dict(zip(zs_pair["pkey"], zs_pair["label_epistatic"].astype(bool)))
        pos_keys = sorted(k for k in shared_keys if label_by_key[k])
        neg_keys = sorted(k for k in shared_keys if not label_by_key[k])
        # Full canonical pool at natural prevalence (no negative subsampling),
        # so these numbers equal Table 1's T3.
        eval_keys = pos_keys + neg_keys
        order = {k: i for i, k in enumerate(eval_keys)}
        zs_pair = zs_pair[zs_pair["pkey"].isin(order)].copy()
        zs_pair["_order"] = zs_pair["pkey"].map(order)
        zs_pair = zs_pair.sort_values("_order")

        lp_aligned = {}
        for model, d in lp_by_model.items():
            d = d.copy()
            d = d[d["pkey"].isin(order)]
            d["_order"] = d["pkey"].map(order)
            lp_aligned[model] = d.sort_values("_order")

        for readout in READOUTS:
            per_model = {}
            for model in MODEL_ORDER:
                if readout == "zero_shot":
                    y = zs_pair["label_epistatic"].to_numpy(bool)
                    s = zs_pair[f"abs_{model}"].to_numpy()
                else:
                    d = lp_aligned[model]
                    # Same labels as zero-shot (canonical set), not the probe file's own flag.
                    y = d["pkey"].map(label_by_key).to_numpy(bool)
                    s = d["epsilon_pred"].abs().to_numpy()
                per_model[model] = compute_curve(y, s, already_subsampled=True)

            # 1/distance baseline on the same pairs and labels as the 5 models.
            # Zero-shot readout: model-free (pairs ranked by 1/distance).
            # Probe readout: 1-feature out-of-fold logistic regression on
            # 1/distance, trained on the same canonical folds as the model probes.
            d = zs_pair
            y = d["label_epistatic"].to_numpy(bool)
            feature = distance_feature(d["distance"].to_numpy(float))
            if readout == "linear_probe":
                score = oof_logistic(feature, y.astype(int), pair_fold(d["variant1"], d["variant2"], folds))
                label = f"{DISTANCE_LABEL} (fitted)"
            else:
                score, label = feature, DISTANCE_LABEL
            per_model[DISTANCE_KEY] = compute_curve(y, score, already_subsampled=True)
            per_model[DISTANCE_KEY]["label"] = label
            # Zero-interaction / no-information curve (constant score) --
            # not drawn separately (it's what the existing chance/prevalence
            # dashed lines already show), only kept here so
            # 28_pairwise_baselines.py can read its AUROC/AUPR from the same
            # place as every other predictor instead of assuming 0.5/prevalence.
            per_model[ZERO_KEY] = compute_curve(y, np.zeros_like(y, dtype=float), already_subsampled=True)

            out[(dataset, readout)] = per_model
    return out


def plot_pr(ax, per_model: dict) -> None:
    for model in MODEL_ORDER:
        c = per_model[model]
        ax.plot(
            c["recall"], c["precision"], lw=2.2, color=COLORS[model],
            label=f"{MODEL_LABELS[model]} (AP={c['ap']:.3f})",
        )
    dist = per_model[DISTANCE_KEY]
    ax.plot(
        dist["recall"], dist["precision"], lw=2.0, color=DISTANCE_COLOR, ls=(0, (5, 2)),
        label=f"{dist.get('label', DISTANCE_LABEL)} (AP={dist['ap']:.3f})",
    )
    baseline = np.mean([per_model[m]["baseline"] for m in MODEL_ORDER])
    ax.axhline(baseline, color="#333333", lw=1.4, ls=(0, (4, 2)), zorder=1, label=f"No-information (prevalence={baseline:.2f})")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Recall", fontsize=22)
    ax.set_ylabel("Precision", fontsize=22)


def plot_roc(ax, per_model: dict) -> None:
    for model in MODEL_ORDER:
        c = per_model[model]
        ax.plot(
            c["fpr"], c["tpr"], lw=2.2, color=COLORS[model],
            label=f"{MODEL_LABELS[model]} (AUROC={c['auroc']:.3f})",
        )
    dist = per_model[DISTANCE_KEY]
    ax.plot(
        dist["fpr"], dist["tpr"], lw=2.0, color=DISTANCE_COLOR, ls=(0, (5, 2)),
        label=f"{dist.get('label', DISTANCE_LABEL)} (AUROC={dist['auroc']:.3f})",
    )
    ax.plot([0, 1], [0, 1], color="#333333", lw=1.4, ls=(0, (4, 2)), zorder=1, label="Chance (AUROC=0.5)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("False positive rate", fontsize=22)
    ax.set_ylabel("True positive rate", fontsize=22)


def make_figure(plot_fn, per_model: dict, title: str, outfile: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    plot_fn(ax, per_model)
    ax.set_title(title, fontsize=25)
    ax.tick_params(labelsize=17)
    # Smaller, fully-opaque (not semi-transparent) legend box -- at the
    # previous fontsize (21) the box was too big for matplotlib's "best"
    # placement to find a genuinely clear spot, so it visually sat on top of
    # (and partly blended into, via framealpha=0.9) a curve. Shrinking the
    # box and making it fully opaque fixes both: "best" now reliably finds a
    # clear corner, and any residual overlap reads as a clean cover, not a
    # blend.
    ax.legend(loc="best", frameon=True, framealpha=1.0, edgecolor="#cccccc", fontsize=13)
    fig.tight_layout()
    fig.savefig(outfile.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(outfile.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Wrote {outfile.with_suffix('.png')}")


def main() -> None:
    ensure_dirs()
    curves = load_all_curves()
    out_dir = OUT / "pairwise" / "cross_dataset"

    rows = []
    for (dataset, readout), per_model in curves.items():
        title = f"{DATASET_LABELS[dataset]}, {READOUT_LABELS[readout]}"
        make_figure(plot_pr, per_model, f"{title} (PR)", out_dir / f"epistasis_pr_{dataset}_{readout}")
        make_figure(plot_roc, per_model, f"{title} (ROC)", out_dir / f"epistasis_roc_{dataset}_{readout}")
        for model, c in per_model.items():
            rows.append(
                {
                    "dataset": dataset,
                    "readout": readout,
                    "model": model,
                    "n": c["n"],
                    "prevalence": c["baseline"],
                    "ap": c["ap"],
                    "auroc": c["auroc"],
                }
            )

    out_df = pd.DataFrame(rows)
    print(out_df.to_string(index=False))
    out_df.to_csv(TABLES / "epistasis_classification_pr_roc_by_readout.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
