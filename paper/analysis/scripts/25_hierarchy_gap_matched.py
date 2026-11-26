#!/usr/bin/env python
"""Matched hierarchy gap: shared loaders and statistics used by 27_hierarchy_gap_modality_balanced.py, which
produces Figure 2 and Table C2 of the paper.

Matched set: the 143 Siraj T2 pairs (128 locus groups). For each pair, the measured interaction epsilon
(ref/alt coded, Appendix A) is compared with the predicted interaction, and the measured marginal effects
of both constituent variants, in the pair's cell type and sequence context, with their predicted marginal
effects. delta_rho = rho_marginal_matched - rho_interaction per model x readout (zero-shot / linear probe).
95% CIs: paired cluster bootstrap over locus groups (2,000 resamples; a pair and its constituent variants
always share a group, so marginal and interaction statistics are resampled together).

The activity-derived marginal proxy and the rescored constituent rows handled below cover six official
SNV-SNV pairs outside the common set. They are not used for the reported results
(n_marginal_proxy_used = 0). Running this script directly also draws an older two-panel figure whose
Panel A reads tables/hierarchy_gap.tsv from a script that is not part of this release; use script 27.
"""
import hashlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy import stats

from common_sets import glm_probe_layer, load_official_pairs
from common import (
    COLORS,
    MODEL_LABELS,
    MODEL_ORDER,
    OUT,
    SHARE,
    TABLES,
    add_variant_key,
    ensure_dirs,
    load_pair_ground_truth,
    load_pair_interactions,
    load_single_ground_truth,
    normalize_cell_type_column,
    read_table,
    save_fig,
)

N_BOOT = 2000
BOOT_SEED = 13

READOUTS = ["zero_shot", "linear_probe"]

# Designated / best-layer per model, as in the linear-probe results
# (AlphaGenome/Enformer/Borzoi: one fixed layer, not swept; NT/Evo2:
# best of 6 swept layers on Siraj, same layer choice used for both T1 and T2
# headline numbers there) -- reused here rather than re-derived on this smaller
# matched subset, to avoid picking a layer that overfits the matched sample.
# One layer per gLM for every probe readout: best single-variant layer
# (common_sets.glm_probe_layer), not a pair-task choice.
LP_LAYER = {m: glm_probe_layer("siraj", m) for m in ["nt", "evo2"]}

# Rescored predictions for constituent rows outside the common set (not used for reported results) --
# new rescored zero_shot predictions for enformer/borzoi/alphagenome for the 7
# (variant, cell_type) rows that were missing from the shared scoring manifest.
MISSING_SNV_RESCORE_ROOT = SHARE.parent / "siraj_missing_snvs_rescore"
MISSING_SNV_RESCORE_DIRS = {
    "enformer": "enformer",
    "borzoi": "borzoi",
    "alphagenome": "alphagenome_pt_16kb",
}


def load_missing_snv_rescue(model: str) -> pd.DataFrame:
    """The 7 newly-scored (variant, cell_type) rows for `model`, in the same
    ["variant_key", "cell_type", "prediction"] schema as
    load_zero_shot_single_predictions (outside the common set; see module docstring)."""
    dirname = MISSING_SNV_RESCORE_DIRS[model]
    path = MISSING_SNV_RESCORE_ROOT / dirname / "variant_summary.missing_snvs_new.tsv"
    df = read_table(path)
    df = normalize_cell_type_column(df)
    df = add_variant_key(df)
    return df[["variant_key", "cell_type", "top_effect"]].rename(columns={"top_effect": "prediction"})


def stable_pair_id(dataset: str, a: str, b: str) -> str:
    """Must match the linear-probing package's build_labels_and_splits.py /
    extract_pair_representations.py::stable_pair_id exactly -- verified 149/149
    Siraj official pairs join correctly against nt/evo2's own hashed pair_id."""
    canonical = "||".join(sorted((a, b)))
    return f"{dataset}_pair_{hashlib.sha256(canonical.encode()).hexdigest()[:20]}"


# ---------------------------------------------------------------------------
# Panel A: existing hierarchy-gap scatter, Siraj only
# ---------------------------------------------------------------------------


def plot_panel_a(ax) -> None:
    merged = read_table(TABLES / "hierarchy_gap.tsv")
    merged = merged[merged["dataset"] == "siraj"].sort_values("model")

    lo = min(merged["t1_spearman"].min(), merged["t2_spearman"].min(), 0) - 0.05
    hi = max(merged["t1_spearman"].max(), merged["t2_spearman"].max(), 0) + 0.05

    ax.plot([lo, hi], [lo, hi], color="#999999", lw=1.0, ls="--", zorder=1, label="y = x")
    ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)
    ax.axvline(0, color="#cccccc", lw=0.8, zorder=0)

    for _, row in merged.iterrows():
        ax.scatter(
            row["t1_spearman"],
            row["t2_spearman"],
            s=90,
            color=COLORS[row["model"]],
            marker="^",
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )

    model_handles = [
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=COLORS[m], markersize=8, label=MODEL_LABELS[m])
        for m in MODEL_ORDER
    ]
    ax.legend(handles=model_handles, title="Model", loc="upper left", frameon=False, fontsize=8, title_fontsize=8)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("T1: marginal-effect rank correlation\n(Spearman rho, significant variants)")
    ax.set_ylabel("T2: interaction rank correlation\n(Spearman rho, significant variants)")
    ax.set_title("A  The hierarchy gap")
    ax.set_aspect("equal", adjustable="box")


# ---------------------------------------------------------------------------
# Panel B: matched hierarchy gap
# ---------------------------------------------------------------------------


def load_matched_pairs() -> pd.DataFrame:
    """The 149 official (SNV-SNV) Siraj pairs, one row each, with their locus
    group_id -- read from AlphaGenome's linear-probing row-level pair table (any
    of the 5 models' own row-level/unique-pair tables gives the identical
    group_id for the same coordinate pair; AlphaGenome chosen arbitrarily)."""
    df = read_table(SHARE / "pair_haplotype" / "linear_probing" / "siraj" / "alphagenome" / "prediction_pair_row_level.tsv.gz")
    df = df[df["mpra_epsilon"].notna()].copy()
    df = normalize_cell_type_column(df)
    df = df[["variant1", "variant2", "cell_type", "group_id", "mpra_epsilon"]].rename(columns={"mpra_epsilon": "I_exp"})
    # Restrict to the canonical Siraj pair set's official rows (tables/common_sets/):
    # both constituent variants are in the single-variant set, so every pair is
    # usable for both readouts.
    official = load_official_pairs("siraj")
    keys = set(zip(official["pkey"], official["cell_type"]))
    df = df[[(tuple(sorted((a, b))), ct) in keys for a, b, ct in zip(df["variant1"], df["variant2"], df["cell_type"])]]
    if len(df) != len(keys):
        raise ValueError(f"matched pairs: {len(df)} of {len(keys)} canonical official pairs found")
    # Siraj epsilon sign convention: the share-folder probe table above still carries Siraj's RELEASED,
    # activity-recoded epsilon. Replace it with the ref/alt-coded epsilon (aa - ar - ra + rr) from the project-root
    # pair table, which is what every other T2 analysis uses. Only signs may differ; magnitudes must agree.
    root = load_pair_ground_truth("siraj")[["variant1", "variant2", "cell_type", "I_exp"]].dropna(subset=["I_exp"])
    root = root.drop_duplicates(["variant1", "variant2", "cell_type"]).rename(columns={"I_exp": "I_exp_refalt"})
    df = df.merge(root, on=["variant1", "variant2", "cell_type"], how="left", validate="one_to_one")
    if df["I_exp_refalt"].isna().any() or not np.allclose(df["I_exp"].abs(), df["I_exp_refalt"].abs(), atol=1e-9):
        raise ValueError("matched pairs: ref/alt epsilon does not match the released epsilon up to sign")
    print(f"[25] sign-harmonised matched-pair epsilon: {int((np.sign(df['I_exp']) != np.sign(df['I_exp_refalt'])).sum())} of {len(df)} flipped")
    df["I_exp"] = df.pop("I_exp_refalt")
    df = df.reset_index(drop=True)
    df["pair_row"] = df.index
    return df


def load_siraj_marginal_activity_proxy(pairs: pd.DataFrame) -> pd.DataFrame:
    """Activity-derived marginal-effect proxy for the 149 official pairs' 298
    constituent (variant, cell_type) rows (validated against measured log2Skew: Spearman rho=0.695 over
    the N=291 rows where both exist). Not used for the reported results (see module docstring).

    variant1's proxy is y_a - y_ref (activity_altref - activity_refref: the
    haplotype with only variant1 mutated, minus the all-reference haplotype);
    variant2's is y_b - y_ref (activity_refalt - activity_refref). This is
    always computed from the SPECIFIC pair (`pair_row`) each variant belongs
    to here, never from some other candidate pair that happens to share the
    same variant -- `load_pair_ground_truth("siraj")`'s activity columns are
    keyed by (variant1, variant2, cell_type), so a variant appearing in
    multiple candidate pairs can have a different joint-haplotype activity
    (and therefore a different proxy value) in each; using the wrong pair's
    activity would silently mix up which locus's proxy is being computed.
    """
    raw = load_pair_ground_truth("siraj")[["variant1", "variant2", "cell_type", "y_ref", "y_a", "y_b"]]
    keyed = pairs[["pair_row", "variant1", "variant2", "cell_type"]].merge(
        raw, on=["variant1", "variant2", "cell_type"], how="left"
    )
    long1 = keyed[["pair_row", "variant1", "cell_type", "y_a", "y_ref"]].rename(columns={"variant1": "variant_key"})
    long1["marginal_effect_proxy"] = long1["y_a"] - long1["y_ref"]
    long2 = keyed[["pair_row", "variant2", "cell_type", "y_b", "y_ref"]].rename(columns={"variant2": "variant_key"})
    long2["marginal_effect_proxy"] = long2["y_b"] - long2["y_ref"]
    out = pd.concat(
        [
            long1[["pair_row", "variant_key", "cell_type", "marginal_effect_proxy"]],
            long2[["pair_row", "variant_key", "cell_type", "marginal_effect_proxy"]],
        ],
        ignore_index=True,
    )
    return out


def load_zero_shot_single_predictions(model: str) -> pd.DataFrame:
    """Single-variant zero-shot predictions for Siraj, read from the zero_shot/ prediction tables."""
    base = SHARE / "single_variant" / "zero_shot" / "siraj"
    if model in {"enformer", "borzoi", "alphagenome"}:
        df = read_table(base / model / "variant_summary.tsv")
        df = normalize_cell_type_column(df)
        df = add_variant_key(df)
        out = df[["variant_key", "cell_type", "top_effect"]].rename(columns={"top_effect": "prediction"})
        rescue = load_missing_snv_rescue(model)
        out = pd.concat([out, rescue], ignore_index=True).drop_duplicates(
            ["variant_key", "cell_type"], keep="last"
        )
        return out
    if model == "nt":
        path = base / "nt" / "nt_siraj_standardized_single_variant_predictions.tsv.gz"
    elif model == "evo2":
        path = base / "evo2" / "evo2_siraj_standardized_single_variant_predictions.tsv.gz"
    else:
        raise ValueError(model)
    df = read_table(path)
    df = add_variant_key(df)
    return df[["variant_key", "prediction"]].drop_duplicates("variant_key")


def _apply_marginal_proxy(variants: pd.DataFrame, proxy: pd.DataFrame) -> pd.DataFrame:
    """Fill `experimental_effect` from the activity-derived proxy wherever the
    real value is null, tagging every row with `marginal_effect_source`. Merged on
    [pair_row, variant_key, cell_type] so each variant only ever picks up the
    proxy value computed from its OWN pair's activity data."""
    variants = variants.merge(proxy, on=["pair_row", "variant_key", "cell_type"], how="left")
    variants["marginal_effect_source"] = np.where(
        variants["experimental_effect"].notna(),
        "siraj_official_log2skew",
        "siraj_activity_recode_proxy",
    )
    variants["experimental_effect"] = variants["experimental_effect"].fillna(variants["marginal_effect_proxy"])
    return variants


def matched_marginal_zero_shot(model: str, pairs: pd.DataFrame, gt: pd.DataFrame, proxy: pd.DataFrame) -> pd.DataFrame:
    variants = pd.concat(
        [
            pairs[["pair_row", "group_id", "cell_type"]].assign(variant_key=pairs["variant1"]),
            pairs[["pair_row", "group_id", "cell_type"]].assign(variant_key=pairs["variant2"]),
        ],
        ignore_index=True,
    )
    pred = load_zero_shot_single_predictions(model)
    if "cell_type" in pred.columns:
        variants = variants.merge(pred, on=["variant_key", "cell_type"], how="left")
    else:
        variants = variants.merge(pred, on="variant_key", how="left")
    variants = variants.merge(gt[["variant_key", "cell_type", "experimental_effect"]], on=["variant_key", "cell_type"], how="left")
    variants = _apply_marginal_proxy(variants, proxy)
    return variants


def matched_marginal_linear_probe(model: str, pairs: pd.DataFrame, proxy: pd.DataFrame) -> pd.DataFrame:
    path = SHARE / "single_variant" / "linear_probing" / "siraj" / model / "prediction_unique.tsv.gz"
    df = read_table(path)
    if "layer" in df.columns and df["layer"].nunique() > 1:
        df = df[df["layer"] == LP_LAYER[model]]
    df = normalize_cell_type_column(df)
    df = df.rename(columns={"variant_id": "variant_key", "y_true": "experimental_effect", "y_pred": "prediction"})
    df = df[["variant_key", "cell_type", "experimental_effect", "prediction"]]

    variants = pd.concat(
        [
            pairs[["pair_row", "group_id", "cell_type"]].assign(variant_key=pairs["variant1"]),
            pairs[["pair_row", "group_id", "cell_type"]].assign(variant_key=pairs["variant2"]),
        ],
        ignore_index=True,
    )
    variants = variants.merge(df, on=["variant_key", "cell_type"], how="left")
    # The linear-probing benchmark has no ROW AT ALL (not just a null y_true)
    # for the 7 rescued (variant, cell_type) rows, so `prediction` stays null
    # here and these pairs are still dropped downstream for this readout --
    # applying the proxy is harmless/consistent but does not raise n_pairs
    # for linear_probe (see module docstring).
    variants = _apply_marginal_proxy(variants, proxy)
    return variants


def matched_interaction_zero_shot(model: str, pairs: pd.DataFrame) -> pd.DataFrame:
    keys = pairs[["pair_row", "group_id", "variant1", "variant2"]]
    merged, _, _ = load_pair_interactions("siraj", siraj_truth_mode="official_subset")
    merged = merged.rename(columns={f"I_{model}": "I_model"})
    merged = merged[["variant1", "variant2", "I_exp", "I_model"]]
    out = keys.merge(merged, on=["variant1", "variant2"], how="left")
    return out[["pair_row", "group_id", "I_exp", "I_model"]]


def matched_interaction_linear_probe(model: str, pairs: pd.DataFrame) -> pd.DataFrame:
    # Measured epsilon is taken from `pairs` (ref/alt-coded, see load_matched_pairs), never from
    # the share-folder probe tables (released, activity-recoded sign). Only the probe prediction comes from the file.
    keys = pairs[["pair_row", "group_id", "variant1", "variant2", "I_exp"]]
    if model in {"alphagenome", "enformer", "borzoi"}:
        df = read_table(SHARE / "pair_haplotype" / "linear_probing" / "siraj" / model / "prediction_pair_row_level.tsv.gz")
        df = df[df["mpra_epsilon"].notna()].copy()
        df = df.rename(columns={"epsilon_pred": "I_model"})
        df = df[["variant1", "variant2", "I_model"]]
        out = keys.merge(df, on=["variant1", "variant2"], how="left")
        return out[["pair_row", "group_id", "I_exp", "I_model"]]

    df = read_table(SHARE / "pair_haplotype" / "linear_probing" / "siraj" / model / "prediction_pair_unique.tsv.gz")
    df = df[df["layer"] == LP_LAYER[model]].copy()
    df = df[df["epsilon_exp"].notna()]
    df = df.rename(columns={"epsilon_pred": "I_model"})

    keys = keys.copy()
    keys["pair_id_hash"] = [stable_pair_id("siraj", a, b) for a, b in zip(keys["variant1"], keys["variant2"])]
    out = keys.merge(df[["pair_id", "I_model"]], left_on="pair_id_hash", right_on="pair_id", how="left")
    return out[["pair_row", "group_id", "I_exp", "I_model"]]


def spearman_or_nan(x, y) -> float:
    z = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(z) < 3 or z["x"].nunique() < 2 or z["y"].nunique() < 2:
        return np.nan
    return float(stats.spearmanr(z["x"], z["y"]).statistic)


def usable_pair_rows_for(model, readout, pairs, gt, proxy):
    """Exact pair-row IDs with complete marginal and interaction data."""
    if readout == "zero_shot":
        marg = matched_marginal_zero_shot(model, pairs, gt, proxy)
        inter = matched_interaction_zero_shot(model, pairs)
    else:
        marg = matched_marginal_linear_probe(model, pairs, proxy)
        inter = matched_interaction_linear_probe(model, pairs)
    inter_valid = inter.dropna(subset=["I_exp", "I_model"])
    marg_complete = marg.dropna(subset=["experimental_effect", "prediction"]).groupby("pair_row").size()
    return set(inter_valid["pair_row"]) & set(marg_complete[marg_complete == 2].index)


def compute_model_readout(
    model: str,
    readout: str,
    pairs: pd.DataFrame,
    gt: pd.DataFrame,
    proxy: pd.DataFrame,
    rng: np.random.Generator,
    restrict_pair_rows: set | None = None,
) -> dict:
    if readout == "zero_shot":
        marg = matched_marginal_zero_shot(model, pairs, gt, proxy)
        inter = matched_interaction_zero_shot(model, pairs)
    else:
        marg = matched_marginal_linear_probe(model, pairs, proxy)
        inter = matched_interaction_linear_probe(model, pairs)

    # Restrict to the common set of pairs where the interaction score AND both
    # constituent variants' marginal scores are all present, so marginal and
    # interaction rho are computed over literally the same pairs.
    inter_valid = inter.dropna(subset=["I_exp", "I_model"])
    marg_complete = (
        marg.dropna(subset=["experimental_effect", "prediction"])
        .groupby("pair_row")
        .size()
    )
    usable_pair_rows = set(inter_valid["pair_row"]) & set(marg_complete[marg_complete == 2].index)
    if restrict_pair_rows is not None:
        usable_pair_rows &= restrict_pair_rows

    inter_used = inter_valid[inter_valid["pair_row"].isin(usable_pair_rows)].reset_index(drop=True)
    marg_used = marg.dropna(subset=["experimental_effect", "prediction"])
    marg_used = marg_used[marg_used["pair_row"].isin(usable_pair_rows)].reset_index(drop=True)

    rho_marginal = spearman_or_nan(marg_used["experimental_effect"], marg_used["prediction"])
    rho_interaction = spearman_or_nan(inter_used["I_exp"], inter_used["I_model"])
    delta = rho_marginal - rho_interaction

    n_pairs = len(usable_pair_rows)
    n_groups = inter_used["group_id"].nunique()
    n_marginal_proxy_used = int((marg_used["marginal_effect_source"] == "siraj_activity_recode_proxy").sum())

    # Paired cluster bootstrap over locus groups. Arrays are indexed by
    # position (0..n_pairs_used-1) rather than pair_row label, and gathered
    # with numpy fancy-indexing per replicate -- much faster than repeated
    # pandas .loc lookups at N_BOOT x 5 models x 2 readouts scale.
    pair_rows_sorted = sorted(usable_pair_rows)
    inter_pos = inter_used.set_index("pair_row").loc[pair_rows_sorted].reset_index()
    i_exp_arr = inter_pos["I_exp"].to_numpy()
    i_model_arr = inter_pos["I_model"].to_numpy()
    group_arr = inter_pos["group_id"].to_numpy()

    marg_pos = marg_used.set_index("pair_row").loc[pair_rows_sorted].reset_index()
    # exactly 2 marginal rows per pair (both constituent variants), in pair_row order
    marg_exp_2d = marg_pos["experimental_effect"].to_numpy().reshape(len(pair_rows_sorted), 2)
    marg_pred_2d = marg_pos["prediction"].to_numpy().reshape(len(pair_rows_sorted), 2)

    group_to_positions = {}
    for pos, g in enumerate(group_arr):
        group_to_positions.setdefault(g, []).append(pos)
    group_to_positions = {g: np.array(v) for g, v in group_to_positions.items()}
    unique_groups = np.array(list(group_to_positions.keys()))

    deltas = []
    r_margs = []
    r_ints = []
    for _ in range(N_BOOT):
        drawn = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        positions = np.concatenate([group_to_positions[g] for g in drawn])
        r_int = spearman_or_nan(i_exp_arr[positions], i_model_arr[positions])
        r_marg = spearman_or_nan(marg_exp_2d[positions].ravel(), marg_pred_2d[positions].ravel())
        if np.isnan(r_int) or np.isnan(r_marg):
            continue
        deltas.append(r_marg - r_int)
        r_margs.append(r_marg)
        r_ints.append(r_int)

    if deltas:
        ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
        marg_ci_low, marg_ci_high = np.percentile(r_margs, [2.5, 97.5])
        inter_ci_low, inter_ci_high = np.percentile(r_ints, [2.5, 97.5])
    else:
        ci_low = ci_high = marg_ci_low = marg_ci_high = inter_ci_low = inter_ci_high = np.nan

    return {
        "model": model,
        "readout": readout,
        "rho_marginal_matched": rho_marginal,
        "rho_interaction": rho_interaction,
        "delta_rho": delta,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "marginal_ci_low": float(marg_ci_low),
        "marginal_ci_high": float(marg_ci_high),
        "interaction_ci_low": float(inter_ci_low),
        "interaction_ci_high": float(inter_ci_high),
        "n_pairs": n_pairs,
        "n_groups": n_groups,
        "n_marginal_proxy_used": n_marginal_proxy_used,
        "n_boot_valid": len(deltas),
    }


def build_panel_b_table() -> pd.DataFrame:
    pairs = load_matched_pairs()
    gt = load_single_ground_truth("siraj")
    proxy = load_siraj_marginal_activity_proxy(pairs)
    rng = np.random.default_rng(BOOT_SEED)

    # One literal pair-ID set for every model and both readouts.  This is
    # stricter than merely matching N and makes the zero-shot/probe bars a
    # genuine paired benchmark.
    shared_pair_rows = set.intersection(*[
        usable_pair_rows_for(model, readout, pairs, gt, proxy)
        for model in MODEL_ORDER for readout in READOUTS
    ])
    rows = [
        compute_model_readout(model, readout, pairs, gt, proxy, rng, shared_pair_rows)
        for model in MODEL_ORDER
        for readout in READOUTS
    ]
    return pd.DataFrame(rows)


READOUT_ALPHA = {"zero_shot": 1.0, "linear_probe": 0.55}
READOUT_HATCH = {"zero_shot": "", "linear_probe": "//"}


def _readout_legend_handles() -> list:
    return [
        Patch(facecolor="#888888", alpha=READOUT_ALPHA["zero_shot"], hatch=READOUT_HATCH["zero_shot"], edgecolor="black", linewidth=0.6, label="Zero-shot"),
        Patch(facecolor="#888888", alpha=READOUT_ALPHA["linear_probe"], hatch=READOUT_HATCH["linear_probe"], edgecolor="black", linewidth=0.6, label="Linear probe"),
    ]


def _plot_quantity_bars(ax, table: pd.DataFrame, value_col: str, lo_col: str, hi_col: str, ylabel: str, title: str) -> None:
    """One quantity (marginal or interaction) per subpanel: for each model, one
    bar for zero-shot and one for linear probing (same model color; alpha AND
    hatch both encode readout, so the two bars stay distinguishable even
    where a model's own color is already light, e.g. Borzoi/AlphaGenome) --
    splitting what used to be 4 bars/model (marginal x interaction x
    zero-shot x linear-probe all in one axis) into a dedicated subpanel per
    quantity is less dense and reads more directly as 'has this number
    changed with probing', model by model."""
    ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)

    x_positions = {m: i for i, m in enumerate(MODEL_ORDER)}
    width = 0.32
    slot_offset = {"zero_shot": -0.5 * width - 0.02, "linear_probe": 0.5 * width + 0.02}

    for _, row in table.iterrows():
        color = COLORS[row["model"]]
        x = x_positions[row["model"]] + slot_offset[row["readout"]]
        value = row[value_col]
        yerr = np.array([[value - row[lo_col]], [row[hi_col] - value]])
        if np.isnan(yerr).any():
            yerr = None
        ax.bar(
            x, value, width=width, color=color, alpha=READOUT_ALPHA[row["readout"]],
            hatch=READOUT_HATCH[row["readout"]], edgecolor="black", linewidth=0.6, zorder=2,
        )
        if yerr is not None:
            ax.errorbar(x, value, yerr=yerr, fmt="none", ecolor="black", elinewidth=0.9, capsize=2.5, zorder=3)

    ax.set_xticks(list(x_positions.values()))
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=15, rotation=20, ha="right")
    ax.set_ylabel(ylabel, fontsize=17)
    ax.set_title(title, loc="left", fontsize=19)
    ax.tick_params(axis="y", labelsize=14)
    # Light shared background tint so panels B/C read as one visually distinct
    # unit, set apart from panel A -- these two use a different, restricted
    # matched-pair population (see module docstring), which is easy to miss
    # if B/C look like a plain continuation of A.
    ax.set_facecolor("#f4f4f6")


def plot_panel_b(ax_marginal, ax_interaction, table: pd.DataFrame) -> None:
    """Two stacked subpanels sharing a y-axis (so the marginal-over-interaction
    gap stays visually comparable): top = marginal, bottom = matched
    interaction, each showing zero-shot vs. linear probing per model. Replaces
    a single dense axis with all 4 bars/model (marginal x interaction x
    zero-shot x linear-probe) -- separating by quantity, not just by readout,
    is the split that actually matches how these numbers should be read."""
    max_hi = max(table["marginal_ci_high"].max(), table["interaction_ci_high"].max())
    min_lo = min(table["marginal_ci_low"].min(), table["interaction_ci_low"].min())

    _plot_quantity_bars(
        ax_marginal, table, "rho_marginal_matched", "marginal_ci_low", "marginal_ci_high",
        ylabel=r"Marginal $\rho$", title="B  Single-variant prediction (matched pairs)",
    )
    _plot_quantity_bars(
        ax_interaction, table, "rho_interaction", "interaction_ci_low", "interaction_ci_high",
        ylabel=r"Interaction $\rho$", title="C  Pairwise-interaction prediction (matched pairs)",
    )
    plt.setp(ax_marginal.get_xticklabels(), visible=False)

    # Shared headroom above the tallest bar/CI (both subpanels use the same
    # ylim) so the marginal-vs-interaction magnitude comparison is preserved,
    # and so the legend on the top subpanel has clear space. Bumped from 0.22
    # to 0.34 -- the bigger legend font (17pt, up from 9pt) needs more room,
    # or it overlaps the tallest (Enformer/AlphaGenome linear-probe) bars.
    ax_marginal.set_ylim(min_lo - 0.05, max_hi + 0.34)
    ax_interaction.set_ylim(min_lo - 0.05, max_hi + 0.34)

    legend_handles = _readout_legend_handles()
    ax_marginal.legend(handles=legend_handles, loc="upper left", frameon=False, fontsize=17)
    ax_interaction.legend(handles=legend_handles, loc="upper left", frameon=False, fontsize=17)


def main() -> None:
    ensure_dirs()

    table = build_panel_b_table()
    out_table = table.drop(columns=["n_boot_valid"])
    out_table.to_csv(TABLES / "hierarchy_gap_panel_b_matched.tsv", sep="\t", index=False)
    print(out_table.to_string(index=False))

    fig = plt.figure(figsize=(16.5, 8.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1.05], hspace=0.12, wspace=0.22)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b_marginal = fig.add_subplot(gs[0, 1])
    ax_b_interaction = fig.add_subplot(gs[1, 1], sharex=ax_b_marginal, sharey=ax_b_marginal)

    plot_panel_a(ax_a)
    plot_panel_b(ax_b_marginal, ax_b_interaction, table)

    save_fig(fig, OUT / "pairwise" / "cross_dataset" / "hierarchy_gap_two_panel")
    plt.close(fig)
    print(f"Wrote {OUT / 'pairwise' / 'cross_dataset' / 'hierarchy_gap_two_panel.png'}")


if __name__ == "__main__":
    main()
