#!/usr/bin/env python3
"""Recreate hierarchy_gap_two_panel with the modality-balanced primary score.

For Enformer, Borzoi, and AlphaGenome, zero-shot marginal and interaction
scores are 0.5 * mean(DNase/ATAC) + 0.5 * mean(H3K). NT/Evo2 and all linear
probe results are unchanged because they have no output-track aggregation.

Matched set
-----------
Panels B/C use the matched set of the 143 T2 pairs (128 locus groups): both constituent variants of each
pair, scored in the pair's cell type, from the canonical common sets (Table C2). Six further official
SNV-SNV pairs (149 in total) have constituent rows that are absent from Siraj's single-variant table (no
log2Skew or emVar flag). The helpers `load_missing_snv_track_scores()` (per-track re-aggregation with the
script-26 algebra) and script 25's activity-derived marginal proxy can score those rows, but they lie
outside the common set and are not used in the reported results (output column
`n_marginal_proxy_used` = 0).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common_sets import load_official_pairs, load_sv_set


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))


def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


base = load_script("hierarchy_gap_matched_base", "25_hierarchy_gap_matched.py")
primary = load_script("primary_modality_balanced", "26_primary_modality_balanced_correlations.py")

TRACK_MODELS = {"enformer", "borzoi", "alphagenome"}
OUT_STEM = base.OUT / "pairwise/cross_dataset/hierarchy_gap_two_panel_modality_balanced"


def variant_key_from_id(series: pd.Series) -> pd.Series:
    return series.astype(str).str.rsplit("|", n=1).str[-1].str.replace(">", ":", regex=False)


def load_primary_scores(chunksize: int = 500_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    single = primary.read_single_balanced(primary.SINGLE_FILES["siraj"], "siraj", chunksize)
    single["variant_key"] = variant_key_from_id(single["variant_id"])

    pair_frames = []
    for model_dir, model in [("enformer", "enformer"), ("borzoi", "borzoi"), ("alphagenome", "alphagenome")]:
        path = primary.PAIR_ROOT / "siraj" / model_dir / "raw_all_scored_tracks_pair_long.tsv.gz"
        pair_frames.append(primary.read_pair_balanced(path, "siraj", model, chunksize))
    pair = pd.concat(pair_frames, ignore_index=True)
    return single, pair


def build_panel_a_table(single: pd.DataFrame, pair: pd.DataFrame) -> pd.DataFrame:
    """Panel A on the canonical Siraj sets: T1 = zero-shot marginal rho over the
    single-variant set's emVar units; T2 = zero-shot interaction rho over the
    pair set's official non-additive rows. Track models use the modality-
    balanced score; NT/Evo2 their sequence-only score."""
    sv = load_sv_set("siraj", sig_only=True)[["variant_key", "cell_type", "experimental_effect"]]
    single = base.normalize_cell_type_column(single.copy())
    pair = base.normalize_cell_type_column(pair.copy())
    official = load_official_pairs("siraj")[["pair_id", "cell_type", "I_exp_official"]]
    zs_pairs, _, _ = base.load_pair_interactions("siraj", siraj_truth_mode="official_subset")

    rows = []
    for model in base.MODEL_ORDER:
        if model in TRACK_MODELS:
            p1 = single[single["model"] == model][["variant_key", "cell_type", "primary_score"]]
            t1 = sv.merge(p1, on=["variant_key", "cell_type"], how="left")["primary_score"]
            p2 = pair[pair["model"] == model][["pair_id", "cell_type", "primary_score"]]
            t2 = official.merge(p2, on=["pair_id", "cell_type"], how="left")["primary_score"]
        else:
            p1 = base.load_zero_shot_single_predictions(model)
            t1 = sv.merge(p1, on="variant_key", how="left")["prediction"]
            p2 = zs_pairs[["pair_id", "cell_type", f"I_{model}"]]
            t2 = official.merge(p2, on=["pair_id", "cell_type"], how="left")[f"I_{model}"]
        if t1.isna().any() or t2.isna().any():
            raise ValueError(f"{model}: missing scores on canonical set (T1 {int(t1.isna().sum())}, T2 {int(t2.isna().sum())})")
        rows.append({
            "dataset": "siraj", "model": model,
            "t1_spearman": float(stats.spearmanr(sv["experimental_effect"], t1).statistic),
            "t2_spearman": float(stats.spearmanr(official["I_exp_official"], t2).statistic),
            "n_t1": len(sv), "n_t2": len(official),
        })
    out = pd.DataFrame(rows).sort_values("model")
    out.to_csv(base.TABLES / "hierarchy_gap_modality_balanced.tsv", sep="\t", index=False)
    return out


def _shard_modality(description: object) -> str:
    """Identical to `modality()` in
    ${PROJECT_ROOT}/scripts/summarize_siraj_full_variant_predictions.py
    -- see the module docstring ("Matched set")."""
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


def _read_missing_snv_shard(model: str, cell_type: str) -> pd.DataFrame:
    """Raw per-track predictions for one model x cell_type's
    `siraj_missing_snvs_rescore` rescue shard, with a `modality` column
    classified exactly as `summarize_siraj_full_variant_predictions.py`'s
    `aggregate_model()`/`prediction_reader()` would (same desc_col-per-model
    mapping, same target_index fallback, same alphagenome joined
    description) -- see module docstring."""
    dirname = base.MISSING_SNV_RESCORE_DIRS[model]
    path = base.MISSING_SNV_RESCORE_ROOT / dirname / f"shard_00000_siraj_{cell_type}.predictions.tsv.gz"
    if not path.exists():
        return pd.DataFrame(columns=["variant_key", "target_description", "target_index", "predicted_effect", "modality"])
    df = pd.read_csv(path, sep="\t")
    df["variant_key"] = (
        df["chrom"].astype(str) + ":" + df["pos"].astype(str) + ":" + df["ref"].astype(str) + ":" + df["alt"].astype(str)
    )
    if model == "enformer":
        effect_col, desc_col = "enformer_delta_log1p", "description"
    elif model == "borzoi":
        effect_col, desc_col = "borzoi_delta_log1p", "target_description"
    else:
        effect_col = "alphagenome_pt_effect"
        desc_col = "target_description" if "target_description" in df.columns else "description"
    df = df.rename(columns={desc_col: "target_description", effect_col: "predicted_effect"})
    if "target_index" not in df.columns:
        for candidate in ["track_index", "global_track_index"]:
            if candidate in df.columns:
                df["target_index"] = df[candidate]
                break
    if "target_index" not in df.columns:
        df["target_index"] = df["target_description"]
    if model == "alphagenome":
        text_cols = [c for c in ["output_type", "target_description", "identifier", "name"] if c in df.columns]
        df["target_description"] = df[text_cols].fillna("").astype(str).agg(" | ".join, axis=1)
    df["modality"] = df["target_description"].map(_shard_modality)
    return df


def load_missing_snv_track_scores(pairs: pd.DataFrame, single: pd.DataFrame) -> pd.DataFrame:
    """Reaggregate the raw per-track rescue-shard predictions into
    "DNase"/"DNase+H3K" track_set means and a `primary_score`, for exactly the
    (variant, cell_type, model) rows that are constituents of the 149
    official Siraj pairs but are absent from `single` (the packaged
    `variant_scores_by_track_set.tsv.gz`, which is inner-joined against
    observed log2Skew upstream and therefore silently drops these rows) --
    see the module docstring ("Matched set").
    Uses the same `balanced_from_tracksets()` algebra as script 26: histone_mean
    is backed out from the DNase+H3K pooled mean and track counts, and
    primary_score is the unweighted mean of accessibility_mean and
    histone_mean."""
    have = set(zip(single["model"], single["variant_key"], single["cell_type"]))
    variant_ct = pd.concat(
        [
            pairs[["cell_type"]].assign(variant_key=pairs["variant1"]),
            pairs[["cell_type"]].assign(variant_key=pairs["variant2"]),
        ],
        ignore_index=True,
    ).drop_duplicates()

    shard_cache: dict = {}
    rows = []
    for model in sorted(TRACK_MODELS):
        for _, r in variant_ct.iterrows():
            vk, ct = r["variant_key"], r["cell_type"]
            if (model, vk, ct) in have:
                continue
            key = (model, ct)
            if key not in shard_cache:
                shard_cache[key] = _read_missing_snv_shard(model, ct)
            shard = shard_cache[key]
            if shard.empty:
                continue
            sub = shard[shard["variant_key"] == vk]
            if sub.empty:
                continue
            dnase = sub[sub["modality"] == "DNase"]
            dnase_h3k = sub[sub["modality"].isin(["DNase", "H3K"])]
            if dnase.empty or dnase_h3k.empty:
                continue
            acc_mean = dnase["predicted_effect"].mean()
            pooled_mean = dnase_h3k["predicted_effect"].mean()
            n_acc = dnase["target_index"].nunique()
            n_total = dnase_h3k["target_index"].nunique()
            n_hist = n_total - n_acc
            if n_hist <= 0:
                continue
            hist_mean = (pooled_mean * n_total - acc_mean * n_acc) / n_hist
            rows.append(
                {
                    "variant_key": vk,
                    "cell_type": ct,
                    "model": model,
                    "dataset": "siraj",
                    "primary_score": (acc_mean + hist_mean) / 2.0,
                }
            )
    return pd.DataFrame(rows, columns=["variant_key", "cell_type", "model", "dataset", "primary_score"])


def install_updated_zero_shot_loaders(single: pd.DataFrame, pair: pd.DataFrame) -> None:
    original_marginal = base.matched_marginal_zero_shot
    original_interaction = base.matched_interaction_zero_shot

    pair_map, _, _ = base.load_pair_interactions("siraj", siraj_truth_mode="official_subset")
    pair_map = pair_map[["pair_id", "cell_type", "variant1", "variant2"]].drop_duplicates()

    rescue = load_missing_snv_track_scores(base.load_matched_pairs(), single)
    single_rescued = pd.concat([single, rescue], ignore_index=True, sort=False)
    print(f"[27] track_set reaggregation rescued {len(rescue)} (model, variant, cell_type) rows: "
          f"{rescue[['model', 'variant_key', 'cell_type']].to_dict('records') if len(rescue) else '[]'}")

    def marginal(model: str, pairs: pd.DataFrame, gt: pd.DataFrame, proxy: pd.DataFrame) -> pd.DataFrame:
        if model not in TRACK_MODELS:
            return original_marginal(model, pairs, gt, proxy)
        variants = pd.concat(
            [
                pairs[["pair_row", "group_id", "cell_type"]].assign(variant_key=pairs["variant1"]),
                pairs[["pair_row", "group_id", "cell_type"]].assign(variant_key=pairs["variant2"]),
            ],
            ignore_index=True,
        )
        pred = single_rescued[single_rescued["model"] == model][["variant_key", "cell_type", "primary_score"]]
        pred = pred.rename(columns={"primary_score": "prediction"})
        variants = variants.merge(pred, on=["variant_key", "cell_type"], how="left")
        variants = variants.merge(
            gt[["variant_key", "cell_type", "experimental_effect"]],
            on=["variant_key", "cell_type"],
            how="left",
        )
        variants = base._apply_marginal_proxy(variants, proxy)
        return variants

    def interaction(model: str, pairs: pd.DataFrame) -> pd.DataFrame:
        if model not in TRACK_MODELS:
            return original_interaction(model, pairs)
        keys = pairs[["pair_row", "group_id", "variant1", "variant2", "cell_type", "I_exp"]]
        keys = keys.merge(pair_map, on=["variant1", "variant2", "cell_type"], how="left")
        pred = pair[pair["model"] == model][["pair_id", "cell_type", "primary_score"]]
        pred = pred.rename(columns={"primary_score": "I_model"})
        out = keys.merge(pred, on=["pair_id", "cell_type"], how="left")
        return out[["pair_row", "group_id", "I_exp", "I_model"]]

    base.matched_marginal_zero_shot = marginal
    base.matched_interaction_zero_shot = interaction


def plot_panel_a(ax, table: pd.DataFrame) -> None:
    lo = min(table["t1_spearman"].min(), table["t2_spearman"].min(), 0) - 0.05
    hi = max(table["t1_spearman"].max(), table["t2_spearman"].max(), 0) + 0.05
    ax.plot([lo, hi], [lo, hi], color="#999999", lw=1.0, ls="--", zorder=1)
    ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)
    ax.axvline(0, color="#cccccc", lw=0.8, zorder=0)
    for _, row in table.iterrows():
        ax.scatter(
            row["t1_spearman"], row["t2_spearman"], s=220,
            color=base.COLORS[row["model"]], marker="^", edgecolors="white",
            linewidths=0.8, zorder=3,
        )
    handles = [
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=base.COLORS[m], markersize=8, label=base.MODEL_LABELS[m])
        for m in base.MODEL_ORDER
    ]
    ax.legend(handles=handles, title="Model", loc="upper left", frameon=False, fontsize=18, title_fontsize=19)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("T1: marginal-effect rank correlation\n(Spearman rho, significant variants)", fontsize=16)
    ax.set_ylabel("T2: interaction rank correlation\n(Spearman rho, significant variant pairs)", fontsize=16)
    ax.set_title("A  The hierarchy gap", fontsize=19)
    ax.tick_params(labelsize=14)
    ax.set_aspect("equal", adjustable="box")


def main() -> None:
    base.ensure_dirs()
    single, pair = load_primary_scores()
    panel_a = build_panel_a_table(single, pair)
    install_updated_zero_shot_loaders(single, pair)

    panel_b = base.build_panel_b_table()
    n_expected = len(load_official_pairs("siraj"))
    if not (panel_b["n_pairs"] == n_expected).all():
        raise ValueError(f"Panel B/C n_pairs {sorted(panel_b['n_pairs'].unique())} != canonical {n_expected}")
    panel_b.drop(columns=["n_boot_valid"]).to_csv(
        base.TABLES / "hierarchy_gap_panel_b_matched_modality_balanced.tsv", sep="\t", index=False
    )

    fig = plt.figure(figsize=(16.5, 8.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1.05], hspace=0.35, wspace=0.22)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1], sharex=ax_b, sharey=ax_b)
    plot_panel_a(ax_a, panel_a)
    base.plot_panel_b(ax_b, ax_c, panel_b)
    # Transparent background for B/C (the base script tints them gray).
    ax_b.set_facecolor("none")
    ax_c.set_facecolor("none")
    base.save_fig(fig, OUT_STEM)
    plt.close(fig)
    print(panel_a.to_string(index=False))
    print(panel_b.drop(columns=["n_boot_valid"]).to_string(index=False))
    print(f"Wrote {OUT_STEM}.png and {OUT_STEM}.pdf")


if __name__ == "__main__":
    main()
