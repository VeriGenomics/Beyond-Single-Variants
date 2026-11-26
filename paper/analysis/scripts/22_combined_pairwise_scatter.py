#!/usr/bin/env python
"""Measured-vs-predicted pairwise interaction (epistasis) scatter, as two
separate figures (one per dataset), each a 2 (row) x 5 (model column) grid:

  combined_Iexp_vs_Imodel_abell.png
    row 1: Abell, zero-shot        -- all pairs, 19 significant pairs highlighted
    row 2: Abell, linear probing   -- all pairs, 19 significant pairs highlighted
  combined_Iexp_vs_Imodel_siraj.png
    row 1: Siraj, zero-shot        -- officially-labeled non-additive pairs
    row 2: Siraj, linear probing   -- officially-labeled non-additive pairs

Layout
------
Previously this was one 4-row combined figure (both datasets stacked). Split
into two separate per-dataset files so each can be read/sized on its own
(and so a reader isn't scrolling past Siraj to compare Abell's two rows, or
vice versa) -- the underlying data/matching logic is unchanged, only the
figure layout. Each panel now also draws a simple OLS regression line (fit
on whichever population that panel's own annotation box reports Spearman
for -- "all pairs" for Abell, the single official-pair population for
Siraj) so the linear trend is visible directly on the scatter, not just
summarized as a rho in the corner. Every font (title, axis labels, tick
labels, legend, annotation box) was also sized up for standalone-figure
legibility, matching the convention already used elsewhere in this project
(e.g. 23_combined_epistasis_pr.py's per-panel figures).

N is matched across models within each row (`restrict_to_common`): not every
model's own raw prediction file covers the same candidate pairs (Enformer/
Borzoi/AlphaGenome's joint-haplotype construction only supports SNV-SNV
pairs -- see pairwise/README.md's "Why N differs" section for the full,
verified breakdown of why). N is *also* matched across the two readouts
within each dataset, not just across models within a row: Abell's
zero-shot row is pinned to the exact same 1783-pair set as its
linear-probing row (linear-probing's own common set, 1783, is a strict
subset of zero-shot's independently-computed common set, 1793, so pinning
to it only trims 10 pairs, never adds missing data) -- so all four Abell
panels-per-column plot literally the same pairs regardless of readout, not
merely the same count. Siraj's two rows already coincide at N=149 by
construction (SNV-vs-indel is a fixed property of a pair, independent of
readout), verified rather than assumed the same way. The 19 Abell
"significant" pairs (highlighted diamonds) already have full N=19 coverage
for every model and need no restriction.

Zero-shot rows reuse the already-computed per-pair score tables (no raw-file
recompute):
  tables/abell_pairwise_interaction_scores.tsv              (all pairs)
  tables/abell_pairwise_significant_interaction_scores.tsv  (19 significant pairs, subset of the above)
  tables/siraj_pairwise_interaction_scores.tsv              (178 officially-labeled non-additive pairs)

Linear-probing rows read the pair-transfer probe's own per-pair predictions
directly from $PREDICTION_TABLES/pair_haplotype/
linear_probing/{dataset}/{model}/prediction_pair_unique.tsv.gz (one row per
unique coordinate pair; probe trained on single variants only, transferred to
held-out four-haplotype pairs). AlphaGenome/Enformer/Borzoi each use one fixed
layer and carry a boolean `flag`/significance column already, plus
variant1/variant2 directly. NT/Evo2 stack all 6 swept layers in one file,
key pairs by a hashed pair_id instead of variant1/variant2 (mapped back via
`build_pair_hash_map`/`stable_pair_id`, matching 25_hierarchy_gap_matched.py's
identical hash), and match column names `epistasis_label`/`epsilon_exp`/
`epsilon_pred` instead of `flag`/`I_exp_fallback`/`I_model`; for each dataset
this script picks the layer with the best macro Spearman on
`task2_continuous` in that model's own pair_summary.tsv (same "best of 6
layers" convention used for the single-variant benchmark).
"""
import os
import hashlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_lib import DISTANCE_COLOR, DISTANCE_MF_LABEL, DISTANCE_KEY, distance_feature, distance_score, load_variant_folds, oof_linear, pair_distance, pair_fold
from common import COLORS, MODEL_LABELS, MODEL_ORDER, OUT, TABLES, corr_stats, ensure_dirs, normalize_cell_type_column
from common_sets import load_official_pairs, load_pair_rows, lp_pair_scores, pair_keys
from common import load_pair_interactions

# 1/distance baseline (zero-shot row: model-free 1/|pos1 - pos2|, see
# baseline_lib.distance_score; probe row: 1-feature OOF linear regression on
# the canonical probe folds, distance_oof_prediction) gets its own 6th
# column in both figures below, styled like the 5 models' "subset only"
# panels (no all-pairs/significant-pairs split of its own -- it's a
# reference baseline, not a benchmarked model).
LOCAL_COLORS = dict(COLORS)
LOCAL_COLORS[DISTANCE_KEY] = DISTANCE_COLOR

CAPTION_NOTE = "ε=0 is the additive null; correlation is undefined for a constant predictor."

LP_ROOT = Path(os.environ.get("PREDICTION_TABLES", Path(os.environ.get("PROJECT_ROOT", ".")) / "prediction_tables")) / \
    "pair_haplotype/linear_probing"
SWEPT_LAYER_MODELS = {"nt", "evo2"}


TRACK_MODELS = ["enformer", "borzoi", "alphagenome"]


def load_modality_balanced_pair_scores(dataset: str) -> pd.DataFrame:
    """Zero-shot modality-balanced pair score for the 3 track models:
    0.5*mean(DNase/ATAC tracks) + 0.5*mean(H3K tracks) of predicted epsilon
    (26_primary_modality_balanced_correlations.py's read_pair_balanced)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "primary_mb", Path(__file__).resolve().parent / "26_primary_modality_balanced_correlations.py"
    )
    primary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(primary)
    frames = []
    for model in TRACK_MODELS:
        path = primary.PAIR_ROOT / dataset / model / "raw_all_scored_tracks_pair_long.tsv.gz"
        frames.append(primary.read_pair_balanced(path, dataset, model, 500_000))
    return normalize_cell_type_column(pd.concat(frames, ignore_index=True))


def modality_balance_table(table: pd.DataFrame, dataset: str, mb: pd.DataFrame) -> pd.DataFrame:
    """Replace I_<track model> with the modality-balanced score (NT/Evo2 unchanged)."""
    out = table.copy()
    keys = ["pair_id"] if dataset == "abell" else ["pair_id", "cell_type"]
    if dataset != "abell":
        out = normalize_cell_type_column(out)
    for model in TRACK_MODELS:
        m = mb[mb["model"] == model][keys + ["primary_score"]].drop_duplicates(keys)
        out = out.drop(columns=[f"I_{model}"]).merge(m.rename(columns={"primary_score": f"I_{model}"}), on=keys, how="left")
    return out


def best_lp_layer(dataset: str, model: str) -> str:
    summary = pd.read_csv(LP_ROOT / dataset / model / "pair_summary.tsv", sep="\t")
    task2 = summary[summary["metric_block"] == "task2_continuous"]
    return task2.loc[task2["spearman"].idxmax(), "layer"]


def stable_pair_id(dataset: str, a: str, b: str) -> str:
    """Must match the linear-probing package's own hashed pair_id exactly (see
    25_hierarchy_gap_matched.py's identically-named helper) -- NT/Evo2's
    linear-probing tables key pairs by this hash instead of variant1/variant2
    directly."""
    canonical = "||".join(sorted((a, b)))
    return f"{dataset}_pair_{hashlib.sha256(canonical.encode()).hexdigest()[:20]}"


def build_pair_hash_map(dataset: str, variant_pairs_df: pd.DataFrame) -> dict:
    """{hashed_pair_id: (variant1, variant2)}, built from a table that already
    has variant1/variant2 for the full candidate population (abell_all/siraj)
    -- avoids depending on the linear-probing package just
    to resolve NT/Evo2's pair_id back to variant identities."""
    return {
        stable_pair_id(dataset, a, b): (a, b)
        for a, b in zip(variant_pairs_df["variant1"], variant_pairs_df["variant2"])
    }


def load_lp_pairs(dataset: str, model: str, hash_map: dict) -> pd.DataFrame:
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
    return df[["variant1", "variant2", "epsilon_exp", "epsilon_pred", "flag"]]


def pkey(a: str, b: str) -> tuple:
    return tuple(sorted((a, b)))


def common_keys(dfs: dict) -> set:
    keysets = {m: set(pkey(a, b) for a, b in zip(d["variant1"], d["variant2"])) for m, d in dfs.items()}
    return set.intersection(*keysets.values())


def restrict_to_common(dfs: dict, common: set | None = None) -> dict:
    """Given {model: df (with variant1/variant2 columns)}, restrict every
    model's df to a common pair-key set -- by default the pair set every
    other model in `dfs` also has a score for (the smallest single model's
    set turns out to already equal this intersection for every dataset x
    readout in this figure, verified, so this is exactly 'subset to the
    lowest N', just computed robustly from the data rather than hardcoded).
    Pass an explicit `common` (e.g. another row's key set) to instead match
    a *different* row's pairs, for comparing the same pairs across readouts."""
    if common is None:
        common = common_keys(dfs)
    out = {}
    for m, d in dfs.items():
        keys = [pkey(a, b) for a, b in zip(d["variant1"], d["variant2"])]
        out[m] = d[[k in common for k in keys]]
    return out


def _add_regression_line(ax, x, y, color) -> None:
    z = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    if len(z) < 3 or z["x"].nunique() < 2:
        return
    slope, intercept = np.polyfit(z["x"], z["y"], 1)
    x_line = np.array([z["x"].min(), z["x"].max()])
    ax.plot(x_line, slope * x_line + intercept, color=color, lw=2.2, alpha=0.9, zorder=4)


def plot_all_with_significant(ax, model: str, x_all, y_all, x_sig, y_sig, show_label: bool) -> None:
    st_all = corr_stats(x_all, y_all)
    ax.scatter(
        x_all, y_all, s=10, alpha=0.35, color=LOCAL_COLORS[model], linewidths=0, zorder=2,
        label="All pairs" if show_label else None,
    )
    _add_regression_line(ax, x_all, y_all, LOCAL_COLORS[model])
    st_sig = corr_stats(x_sig, y_sig)
    ax.scatter(
        x_sig, y_sig, s=70, alpha=0.95, color=LOCAL_COLORS[model], edgecolors="black", linewidths=1.0,
        marker="D", zorder=5, label="Significant pairs" if show_label else None,
    )
    ax.axhline(0, color="#777777", lw=0.8)
    ax.axvline(0, color="#777777", lw=0.8)
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(ylo, yhi + 0.26 * (yhi - ylo))
    ax.text(
        0.03, 0.97,
        f"All: N={st_all['n']:,}, Spearman={st_all['spearman_rho']:.3f}\n"
        f"Significant: N={st_sig['n']}, Spearman={st_sig['spearman_rho']:.3f}",
        transform=ax.transAxes, va="top", ha="left", fontsize=14,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 3},
    )


def plot_subset_only(ax, model: str, x, y) -> None:
    st = corr_stats(x, y)
    ax.scatter(x, y, s=16, alpha=0.7, color=LOCAL_COLORS[model], linewidths=0, zorder=2)
    _add_regression_line(ax, x, y, LOCAL_COLORS[model])
    ax.axhline(0, color="#777777", lw=0.8)
    ax.axvline(0, color="#777777", lw=0.8)
    ax.text(
        0.03, 0.97,
        f"N={st['n']:,}\nSpearman={st['spearman_rho']:.3f}\nPearson={st['pearson_r']:.3f}",
        transform=ax.transAxes, va="top", ha="left", fontsize=14,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 3},
    )


def distance_oof_prediction(df: pd.DataFrame, y_col: str, folds: pd.Series) -> np.ndarray:
    """OOF distance-only prediction for `df[y_col]`, aligned to df's own row
    order (df must have variant1/variant2 columns)."""
    dist = pair_distance(df["variant1"], df["variant2"])
    fold = pair_fold(df["variant1"], df["variant2"], folds)
    return oof_linear(distance_feature(dist), df[y_col].to_numpy(float), fold)


def make_abell_figure(row1: dict, row2: dict, abell_sig: pd.DataFrame, folds: pd.Series) -> None:
    n_cols = len(MODEL_ORDER) + 1
    fig, axes = plt.subplots(2, n_cols, figsize=(24 * n_cols / len(MODEL_ORDER), 9.5))

    for col_idx, model in enumerate(MODEL_ORDER):
        ax = axes[0, col_idx]
        z_all = row1[model]
        z_sig = abell_sig[["I_exp_fallback", f"I_{model}"]].dropna()
        plot_all_with_significant(
            ax, model, z_all["I_exp_fallback"], z_all["prediction"],
            z_sig["I_exp_fallback"], z_sig[f"I_{model}"], show_label=(col_idx == 0),
        )
        ax.tick_params(labelsize=14)
        ax.set_title(MODEL_LABELS[model], fontsize=21)
        if col_idx == 0:
            ax.set_ylabel("Abell -- zero-shot\nPredicted interaction score", fontsize=17)

        ax = axes[1, col_idx]
        lp = row2[model]
        lp_sig = lp[lp["flag"]]
        plot_all_with_significant(
            ax, model, lp["epsilon_exp"], lp["epsilon_pred"],
            lp_sig["epsilon_exp"], lp_sig["epsilon_pred"], show_label=False,
        )
        ax.tick_params(labelsize=14)
        ax.set_xlabel("Measured interaction score", fontsize=17)
        if col_idx == 0:
            ax.set_ylabel("Abell -- linear probing\nPredicted interaction score", fontsize=17)

    dist_col = len(MODEL_ORDER)
    top_src = row1[MODEL_ORDER[0]][["variant1", "variant2", "I_exp_fallback"]]
    bot_src = row2[MODEL_ORDER[0]][["variant1", "variant2", "epsilon_exp"]]
    dist_top = distance_score(top_src["variant1"], top_src["variant2"])
    dist_bot = distance_oof_prediction(bot_src, "epsilon_exp", folds)  # probe row: fitted on canonical folds

    ax = axes[0, dist_col]
    plot_subset_only(ax, DISTANCE_KEY, top_src["I_exp_fallback"], dist_top)
    ax.tick_params(labelsize=14)
    ax.set_title(DISTANCE_MF_LABEL, fontsize=21, color=DISTANCE_COLOR)

    ax = axes[1, dist_col]
    plot_subset_only(ax, DISTANCE_KEY, bot_src["epsilon_exp"], dist_bot)
    ax.set_title(f"{DISTANCE_MF_LABEL} (fitted)", fontsize=17, color=DISTANCE_COLOR)
    ax.tick_params(labelsize=14)
    ax.set_xlabel("Measured interaction score", fontsize=17)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#555555", markeredgecolor="none",
                   markersize=11, alpha=0.9, label="All pairs"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor="#555555", markeredgecolor="black",
                   markersize=11, alpha=0.95, label="Significant pairs"),
        plt.Line2D([0], [0], color="#555555", lw=2.2, label="Regression (all pairs)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.96), frameon=False, fontsize=16)
    fig.suptitle("Abell: measured vs. predicted pairwise interaction effects (epistasis)", fontsize=22, y=1.03)

    fig.text(0.5, 0.005, CAPTION_NOTE, ha="center", va="bottom", fontsize=11, style="italic", color="#444444")
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    outfile = OUT / "pairwise" / "cross_dataset" / "combined_Iexp_vs_Imodel_abell"
    fig.savefig(outfile.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.1)
    fig.savefig(outfile.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"Wrote {outfile.with_suffix('.png')}")


def make_siraj_figure(row3: dict, row4: dict, folds: pd.Series) -> None:
    n_cols = len(MODEL_ORDER) + 1
    fig, axes = plt.subplots(2, n_cols, figsize=(24 * n_cols / len(MODEL_ORDER), 9.5))

    for col_idx, model in enumerate(MODEL_ORDER):
        ax = axes[0, col_idx]
        z = row3[model]
        plot_subset_only(ax, model, z["I_exp_fallback"], z["prediction"])
        ax.tick_params(labelsize=14)
        ax.set_title(MODEL_LABELS[model], fontsize=21)
        if col_idx == 0:
            ax.set_ylabel("Siraj -- zero-shot\nPredicted interaction score", fontsize=17)

        ax = axes[1, col_idx]
        lp = row4[model]
        plot_subset_only(ax, model, lp["epsilon_exp"], lp["epsilon_pred"])
        ax.tick_params(labelsize=14)
        ax.set_xlabel("Measured interaction score", fontsize=17)
        if col_idx == 0:
            ax.set_ylabel("Siraj -- linear probing\nPredicted interaction score", fontsize=17)

    dist_col = len(MODEL_ORDER)
    top_src = row3[MODEL_ORDER[0]][["variant1", "variant2", "I_exp_fallback"]]
    bot_src = row4[MODEL_ORDER[0]][["variant1", "variant2", "epsilon_exp"]]
    dist_top = distance_score(top_src["variant1"], top_src["variant2"])
    dist_bot = distance_oof_prediction(bot_src, "epsilon_exp", folds)  # probe row: fitted on canonical folds

    ax = axes[0, dist_col]
    plot_subset_only(ax, DISTANCE_KEY, top_src["I_exp_fallback"], dist_top)
    ax.tick_params(labelsize=14)
    ax.set_title(DISTANCE_MF_LABEL, fontsize=21, color=DISTANCE_COLOR)

    ax = axes[1, dist_col]
    plot_subset_only(ax, DISTANCE_KEY, bot_src["epsilon_exp"], dist_bot)
    ax.set_title(f"{DISTANCE_MF_LABEL} (fitted)", fontsize=17, color=DISTANCE_COLOR)
    ax.tick_params(labelsize=14)
    ax.set_xlabel("Measured interaction score", fontsize=17)

    fig.text(0.5, 0.005, CAPTION_NOTE, ha="center", va="bottom", fontsize=11, style="italic", color="#444444")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    outfile = OUT / "pairwise" / "cross_dataset" / "combined_Iexp_vs_Imodel_siraj"
    fig.savefig(outfile.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.1)
    fig.savefig(outfile.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"Wrote {outfile.with_suffix('.png')}")


def zero_shot_pair_scores(dataset: str) -> pd.DataFrame:
    """Zero-shot I_<model> on the canonical pair rows: modality-balanced score
    for the 3 track models, sequence-only score for NT/Evo2."""
    rows = load_pair_rows(dataset)
    zs, _, _ = load_pair_interactions(dataset, siraj_truth_mode="full_activity_recode")
    zs = normalize_cell_type_column(zs)
    if dataset == "abell":
        zs["cell_type"] = "GM12878"
    zs = modality_balance_table(zs, dataset, load_modality_balanced_pair_scores(dataset))
    out = rows.merge(zs[["pair_id", "cell_type"] + [f"I_{m}" for m in MODEL_ORDER]], on=["pair_id", "cell_type"], how="left")
    if out[[f"I_{m}" for m in MODEL_ORDER]].isna().any().any():
        raise ValueError(f"{dataset}: missing zero-shot scores on the canonical pair set")
    return out


def build_rows():
    """Figure 3 populations on the canonical pair sets (tables/common_sets/).
    Abell: all set pairs (19 official non-additive highlighted); Siraj: set
    rows that are officially non-additive with a measured epsilon. Measured
    epsilon comes from the set for both readouts; same rows for every model."""
    rows = {}
    for dataset in ["abell", "siraj"]:
        zs = zero_shot_pair_scores(dataset)
        if dataset == "siraj":
            zs = zs[zs["is_nonadditive"] & zs["I_exp_official"].notna()]
        measured = "I_exp_official" if dataset == "siraj" else "I_exp_fallback"
        keep = set(zip(zs["pkey"], zs["cell_type"]))
        zs_rows, lp_rows = {}, {}
        for m in MODEL_ORDER:
            zs_rows[m] = zs[["variant1", "variant2", measured, f"I_{m}"]].rename(
                columns={measured: "I_exp_fallback", f"I_{m}": "prediction"}).reset_index(drop=True)
            lp = lp_pair_scores(dataset, m)
            lp = lp[[k in keep for k in zip(lp["pkey"], lp["cell_type"])]]
            lp = zs[["pkey", "cell_type", "variant1", "variant2", measured, "is_nonadditive"]].merge(
                lp[["pkey", "cell_type", "epsilon_pred"]], on=["pkey", "cell_type"], how="left")
            lp_rows[m] = lp.rename(columns={measured: "epsilon_exp", "is_nonadditive": "flag"})[
                ["variant1", "variant2", "epsilon_exp", "epsilon_pred", "flag"]]
            for name, d in [("zero-shot", zs_rows[m]), ("linear-probe", lp_rows[m])]:
                if len(d) != len(keep) or d.isna().any().any():
                    raise ValueError(f"{dataset} {name} {m}: incomplete on canonical set")
        rows[dataset] = (zs_rows, lp_rows, zs)
        print(f"{dataset}: n={len(keep)} for every model, both readouts")
    abell_zs_table = rows["abell"][2]
    abell_sig = abell_zs_table[abell_zs_table["is_nonadditive"]]
    return rows["abell"][0], rows["abell"][1], abell_sig, rows["siraj"][0], rows["siraj"][1]


def main() -> None:
    ensure_dirs()
    row1, row2, abell_sig, row3, row4 = build_rows()
    make_abell_figure(row1, row2, abell_sig, load_variant_folds("abell"))
    make_siraj_figure(row3, row4, load_variant_folds("siraj"))


if __name__ == "__main__":
    main()
