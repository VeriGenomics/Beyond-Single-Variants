#!/usr/bin/env python
"""Abell-style variant-prioritization evaluation for all 5 models, using EXISTING
single-variant predictions only (no new inference).

Ground truth: the official Abell S4 allelic-hit definition (`padj_allele<0.05 & padj_expr<0.05`),
read from the wide S4 table and checked against `github.com/nsabell/mpra-v2`. The loaders below read
that table directly rather than common.load_single_ground_truth (a differently processed long table
that yields a different hit count).

Common coverage (sections A-D)
------------------------------
Sections A-D previously ranked/scored each model within its OWN scored-variant
pool (Enformer/Borzoi/Evo2=26,912; AlphaGenome=29,461; NT=24,120) -- the same
"different models scored over different pools" fairness issue already fixed
elsewhere in this project (pairwise/single-variant-correlation figures).
`build_frames` now takes an optional `restrict_to` set; `main()` passes the
intersection of all 5 models' coverage (`common_coverage_variants()`), which
equals NT's own coverage exactly (24,120 variants, verified to be a strict
subset of every other model's). The matched hit count in that intersection is
912 (vs. 1,257 in the full 29,565-variant catalog) -- this is a DIFFERENT
number from the "1,055" figure used in the single-variant-correlation
figures elsewhere in this project, which comes from a different (long-table,
mean-padj) hit definition; do not conflate the two. Section F (exact Enformer
PC reproduction) is untouched -- it uses a genome-wide chr22 background, an
unrelated population.

Two distinct analyses -- do not conflate:
- "Exact Abell reproduction" (section F): the paper's own precomputed Enformer PC1/PC2 scores
  and its own genome-wide chr22 background file -> a genuine *genome-wide* percentile.
- "Cross-model Abell-style analysis" (sections A-D): each model's own existing score
  (`max_abs_effect` for track models, `|delta|` for NT/Evo2) ranked *within the tested Abell
  variant pool only*, because no genome-wide background exists for Borzoi/AlphaGenome/NT/Evo2.

Outputs:
  tables/abell_style_ks_tests.tsv
  tables/abell_style_percentile_enrichment.tsv
  tables/abell_style_classification.tsv
  tables/abell_style_within_locus.tsv
  tables/abell_style_exact_enformer_pc_reproduction.tsv
  single_variant/abell/prioritization/abell_style_combined_panels.{png,pdf}
  single_variant/abell/prioritization/abell_model_score_ecdf_hits_vs_nonhits.{png,pdf}
  single_variant/abell/prioritization/abell_hit_enrichment_by_percentile.{png,pdf}
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, ks_2samp, rankdata

import importlib.util
import sys
from pathlib import Path

from common import COLORS, MODEL_LABELS, MODEL_ORDER, OUT, PROJECT, SHARE, TABLES, ensure_dirs, save_fig
from common_sets import load_sv_set

_spec = importlib.util.spec_from_file_location("fixed_tracksets", Path(__file__).resolve().parent / "17_fixed_tracksets_significant_only.py")
FIXED = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FIXED)

PRIORITIZATION_OUT = OUT / "single_variant" / "abell" / "prioritization"
EXTERNAL = PROJECT / "abell_audit" / "external_reference" / "nsabell_mpra-v2_annotation"
N_BOOT = 2000


# ------------------------------------------------------------------ utilities

def manual_auroc(scores, labels):
    scores = np.asarray(scores)
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(scores)
    return (ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def manual_auprc(scores, labels):
    scores = np.asarray(scores)
    labels = np.asarray(labels).astype(bool)
    n_pos = labels.sum()
    if n_pos == 0:
        return np.nan
    order = np.argsort(-scores)
    lab_sorted = labels[order]
    tp = np.cumsum(lab_sorted)
    fp = np.cumsum(~lab_sorted)
    precision = tp / (tp + fp)
    recall = tp / n_pos
    recall_prev = np.concatenate([[0], recall[:-1]])
    return np.sum((recall - recall_prev) * precision * lab_sorted)


def bootstrap_ci(scores, labels, fn, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    n = len(scores)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        l = labels[idx]
        if l.sum() == 0 or l.sum() == n:
            continue
        stats.append(fn(scores[idx], l))
    if not stats:
        return np.nan, np.nan
    return np.percentile(stats, 2.5), np.percentile(stats, 97.5)


def fisher_or_ci(a, b, c, d):
    """Haldane-Anscombe corrected log-OR CI."""
    ac, bc, cc, dc = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    logor = np.log((ac * dc) / (bc * cc))
    se = np.sqrt(1 / ac + 1 / bc + 1 / cc + 1 / dc)
    return np.exp(logor - 1.96 * se), np.exp(logor + 1.96 * se)


# ------------------------------------------------------------------ ground truth

def load_ground_truth():
    s4 = pd.read_csv(
        PROJECT / "share/abell_mpra_hg38_full/abell_supp_table_s4_single_variant_effects.hg38.full.wide.tsv.gz",
        sep="\t",
    )
    s4["variant_key"] = s4["hg38_chrom"] + ":" + s4["hg38_pos"].astype(str) + ":" + s4["hg38_ref"] + ":" + s4["hg38_alt"]
    s4["hit"] = (s4["padj_allele"] < 0.05) & (s4["padj_expr"] < 0.05)
    # some 1KGControl-pool rows have a corrupted geneID field (literal "+"/"-" strand tokens)
    s4["valid_locus"] = s4["geneID"].astype(str).str.match(r"^ENSG\d+$")

    per_variant = s4.groupby("variant_key").agg(
        hit=("hit", "any"), log2FoldChange_allele=("log2FoldChange_allele", "first")
    ).reset_index()
    locus_rows = s4[s4["valid_locus"]].copy()
    return s4, per_variant, locus_rows


def load_model_score(model: str) -> pd.Series:
    """Unsigned primary score (`max|effect|` for track models, `|delta|` for NT/Evo2)."""
    if model in {"enformer", "borzoi", "alphagenome"}:
        summ = pd.read_csv(SHARE / f"single_variant/zero_shot/abell/{model}/variant_summary.tsv", sep="\t")
        summ = summ.drop_duplicates(subset=["chrom", "pos", "ref", "alt"])
        summ["variant_key"] = summ["chrom"] + ":" + summ["pos"].astype(str) + ":" + summ["ref"] + ":" + summ["alt"]
        return summ.set_index("variant_key")["max_abs_effect"]
    if model in {"nt", "evo2"}:
        # Same sources the canonical common set was built from (NT includes the
        # 202 rescored SNVs), so every set variant has a score.
        pred = FIXED.load_nt_abell_predictions_patched() if model == "nt" else FIXED.load_sequence_only_predictions_corrected("abell", "evo2")
        return pred.drop_duplicates("variant_key").set_index("variant_key")["prediction"].abs()
    raise ValueError(model)


MODEL_KEY_TO_LABEL = {m: MODEL_LABELS[m] for m in MODEL_ORDER}
LABEL_COLORS = {MODEL_LABELS[m]: COLORS[m] for m in MODEL_ORDER}


def common_coverage_variants() -> set:
    """Canonical Abell single-variant set (tables/common_sets/, built by
    00_build_common_sets.py): variants all 5 models score in both readouts."""
    return set(load_sv_set("abell")["variant_key"])


def build_frames(per_variant, restrict_to: set | None = None):
    """`restrict_to`: if given, every model is joined against this same
    variant set (rather than its own full coverage) before ranking, so
    percentiles and hit counts are computed over one common population for
    all 5 models (ranking within each model's own coverage would differ in N by up to
    ~22% between AlphaGenome and NT)."""
    frames = {}
    pv = per_variant.set_index("variant_key")
    if restrict_to is not None:
        pv = pv.loc[pv.index.isin(restrict_to)]
    for m in MODEL_ORDER:
        prim = load_model_score(m)
        if restrict_to is not None:
            prim = prim.loc[prim.index.isin(restrict_to)]
        df = pv[["hit"]].join(prim.rename("primary"), how="inner").dropna()
        if restrict_to is not None and len(df) != len(restrict_to):
            raise ValueError(f"{m}: scores for {len(df)} of {len(restrict_to)} set variants")
        df["pct_within_abell"] = rankdata(df["primary"].values) / len(df)
        frames[MODEL_LABELS[m]] = df
    return frames


# ------------------------------------------------------------------ A/B/C/D analyses

def section_a_ks(frames):
    rows = []
    for label, df in frames.items():
        hitp = df.loc[df["hit"], "pct_within_abell"].values
        nonp = df.loc[~df["hit"], "pct_within_abell"].values
        stat, p = ks_2samp(hitp, nonp)
        rng = np.random.default_rng(1)
        diffs = [
            np.median(hitp[rng.integers(0, len(hitp), len(hitp))]) - np.median(nonp[rng.integers(0, len(nonp), len(nonp))])
            for _ in range(N_BOOT)
        ]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({"model": label, "n_hit": len(hitp), "n_nonhit": len(nonp), "ks_statistic": stat, "ks_pvalue": p,
                     "median_pct_hit": np.median(hitp), "median_pct_nonhit": np.median(nonp),
                     "median_diff": np.median(hitp) - np.median(nonp), "median_diff_ci_lo": lo, "median_diff_ci_hi": hi})
    return pd.DataFrame(rows)


def section_b_enrichment(frames):
    thresholds = [0.50, 0.25, 0.10, 0.05, 0.02, 0.01]
    rows = []
    for label, df in frames.items():
        n_total = len(df)
        n_hit_total = df["hit"].sum()
        bg_rate = n_hit_total / n_total
        for t in thresholds:
            cut = df["pct_within_abell"] >= (1 - t)
            n_in = cut.sum()
            hit_in = df.loc[cut, "hit"].sum()
            hit_rate = hit_in / n_in if n_in else np.nan
            a, b = hit_in, n_in - hit_in
            c, d = n_hit_total - hit_in, (n_total - n_in) - (n_hit_total - hit_in)
            odds, fp = fisher_exact([[a, b], [c, d]])
            lo, hi = fisher_or_ci(a, b, c, d)
            rows.append({"model": label, "top_pct": t, "n_variants": int(n_in), "n_hits": int(hit_in),
                         "hit_rate": hit_rate, "background_hit_rate": bg_rate,
                         "fold_enrichment": hit_rate / bg_rate if bg_rate else np.nan,
                         "odds_ratio": odds, "or_ci_lo": lo, "or_ci_hi": hi, "fisher_p": fp})
    return pd.DataFrame(rows)


def section_c_classification(frames):
    rows = []
    for label, df in frames.items():
        scores, labels = df["primary"].values, df["hit"].values
        auroc, auprc = manual_auroc(scores, labels), manual_auprc(scores, labels)
        a_lo, a_hi = bootstrap_ci(scores, labels, manual_auroc, seed=2)
        p_lo, p_hi = bootstrap_ci(scores, labels, manual_auprc, seed=3)
        rows.append({"model": label, "n": len(df), "n_hit": int(labels.sum()),
                     "auroc": auroc, "auroc_ci_lo": a_lo, "auroc_ci_hi": a_hi,
                     "auprc": auprc, "auprc_ci_lo": p_lo, "auprc_ci_hi": p_hi, "baseline_auprc": labels.mean()})
    return pd.DataFrame(rows)


def section_d_within_locus(frames, locus_rows):
    rows = []
    for label, df in frames.items():
        lr = locus_rows.merge(df[["primary", "pct_within_abell"]], left_on="variant_key", right_index=True, how="inner")
        lr["locus_rank"] = lr.groupby("geneID")["primary"].rank(ascending=False, method="average")
        lr["locus_n"] = lr.groupby("geneID")["primary"].transform("size")
        lr["locus_pct_rank"] = 1 - (lr["locus_rank"] - 1) / lr["locus_n"]

        loci_with_hit = lr.groupby("geneID")["hit"].any()
        valid_loci = loci_with_hit[loci_with_hit].index
        lr_valid = lr[lr["geneID"].isin(valid_loci)]
        hit_rows = lr_valid[lr_valid["hit"]]

        def top_k_recall(k):
            return lr_valid.groupby("geneID").apply(
                lambda g: (g.loc[g["hit"], "locus_rank"] <= k).any(), include_groups=False
            ).mean()

        top1, top3, top5 = top_k_recall(1), top_k_recall(3), top_k_recall(5)

        loci_arr = np.array(list(valid_loci))
        lr_by_locus = {g: sub for g, sub in lr_valid.groupby("geneID")}
        rng = np.random.default_rng(4)
        mean_boot, top1_boot = [], []
        for _ in range(500):
            sampled = rng.choice(loci_arr, size=len(loci_arr), replace=True)
            sub_hits, sub_top1 = [], []
            for g in sampled:
                sub = lr_by_locus[g]
                sub_hits.extend(sub.loc[sub["hit"], "locus_pct_rank"].tolist())
                sub_top1.append((sub.loc[sub["hit"], "locus_rank"] <= 1).any())
            if sub_hits:
                mean_boot.append(np.mean(sub_hits))
            top1_boot.append(np.mean(sub_top1))
        mp_lo, mp_hi = np.percentile(mean_boot, [2.5, 97.5])
        t1_lo, t1_hi = np.percentile(top1_boot, [2.5, 97.5])

        rows.append({"model": label, "n_loci_with_hit": len(valid_loci), "n_hit_rows": len(hit_rows),
                     "mean_locus_pct_rank_of_hits": hit_rows["locus_pct_rank"].mean(), "mean_ci_lo": mp_lo, "mean_ci_hi": mp_hi,
                     "median_locus_pct_rank_of_hits": hit_rows["locus_pct_rank"].median(),
                     "top1_recall": top1, "top1_ci_lo": t1_lo, "top1_ci_hi": t1_hi, "top3_recall": top3, "top5_recall": top5})
    return pd.DataFrame(rows)


def section_f_exact_enformer_reproduction(s4):
    pcs = pd.read_csv(EXTERNAL / "enformerPCs.txt", sep="\t", header=None)
    pcs.columns = ["chrom", "pos", "rsid", "ref", "alt"] + [f"PC{i}" for i in range(pcs.shape[1] - 5)]
    bg = pd.read_csv(EXTERNAL / "enformerPCs_chr22_background.txt", sep="\t")

    s4_hg19 = s4.drop_duplicates(subset=["hg19_chrom", "hg19_pos", "hg19_ref", "hg19_alt"])
    merged = s4_hg19.merge(pcs, left_on=["hg19_chrom", "hg19_pos", "hg19_ref", "hg19_alt"], right_on=["chrom", "pos", "ref", "alt"])

    rows = []
    for pc_col, bg_col, label in [("PC0", "PC0", "PC1"), ("PC1", "PC1", "PC2")]:
        all_vals = np.concatenate([merged[pc_col].values, bg[bg_col].values])
        genome_wide_pct = 1 - (rankdata(np.abs(all_vals)) / len(all_vals))
        abell_pct = genome_wide_pct[: len(merged)]
        hitp, nonp = abell_pct[merged["hit"].values], abell_pct[~merged["hit"].values]
        stat, p = ks_2samp(hitp, nonp)
        rows.append({"pc": label, "n_hit": len(hitp), "n_nonhit": len(nonp),
                     "median_genomewide_pct_hit": np.median(hitp), "median_genomewide_pct_nonhit": np.median(nonp),
                     "ks_statistic": stat, "ks_pvalue": p})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures

def plot_ecdf_standalone(frames, ks_df):
    fig, axes = plt.subplots(1, 5, figsize=(22, 4), dpi=140, sharey=True)
    for ax, label in zip(axes, [MODEL_LABELS[m] for m in MODEL_ORDER]):
        df = frames[label]
        hitp = df.loc[df["hit"], "pct_within_abell"].values
        nonp = df.loc[~df["hit"], "pct_within_abell"].values
        r = ks_df.set_index("model").loc[label]
        ax.plot(np.sort(hitp), np.linspace(0, 1, len(hitp)), color="crimson", label=f"hit (n={len(hitp)})")
        ax.plot(np.sort(nonp), np.linspace(0, 1, len(nonp)), color="steelblue", label=f"non-hit (n={len(nonp)})")
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{label}\nKS={r['ks_statistic']:.3f}, p={r['ks_pvalue']:.2g}")
        ax.set_xlabel("within-Abell score percentile")
        ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("ECDF")
    save_fig(fig, PRIORITIZATION_OUT / "abell_model_score_ecdf_hits_vs_nonhits")
    plt.close(fig)


def plot_enrichment_standalone(enrich_df):
    fig, ax = plt.subplots(figsize=(7, 5), dpi=140)
    for label in enrich_df["model"].unique():
        sub = enrich_df[enrich_df["model"] == label]
        ax.plot([t * 100 for t in sub["top_pct"]], sub["fold_enrichment"], marker="o", label=label, color=LABEL_COLORS[label])
    ax.axhline(1, ls="--", color="gray", lw=0.8)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Top X% of model score")
    ax.set_ylabel("Fold enrichment of allelic hits")
    ax.set_title("Abell allelic-hit enrichment by score percentile")
    ax.legend()
    save_fig(fig, PRIORITIZATION_OUT / "abell_hit_enrichment_by_percentile")
    plt.close(fig)


def plot_combined(frames, ks_df, enrich_df, class_df):
    top1_df = enrich_df[enrich_df["top_pct"] == 0.01].set_index("model")["fold_enrichment"]

    fig = plt.figure(figsize=(20, 9), dpi=140)
    gs = gridspec.GridSpec(2, 10, figure=fig, height_ratios=[1, 1.15], hspace=0.42, wspace=1.2)

    ecdf_axes = [fig.add_subplot(gs[0, i * 2:i * 2 + 2]) for i in range(5)]
    for ax, label in zip(ecdf_axes, [MODEL_LABELS[m] for m in MODEL_ORDER]):
        df = frames[label]
        hitp = df.loc[df["hit"], "pct_within_abell"].values
        nonp = df.loc[~df["hit"], "pct_within_abell"].values
        r = ks_df.set_index("model").loc[label]
        ax.plot(np.sort(hitp), np.linspace(0, 1, len(hitp)), color="crimson", label=f"hit (n={len(hitp)})")
        ax.plot(np.sort(nonp), np.linspace(0, 1, len(nonp)), color="steelblue", label=f"non-hit (n={len(nonp)})")
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{label}\nKS={r['ks_statistic']:.3f}, p={r['ks_pvalue']:.2g}", fontsize=10)
        ax.set_xlabel("within-Abell score percentile", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=6.5, loc="lower right")
    ecdf_axes[0].set_ylabel("ECDF", fontsize=9)
    fig.text(0.11, 0.92, "A", fontsize=16, fontweight="bold")

    ax_enrich = fig.add_subplot(gs[1, 0:5])
    for label in enrich_df["model"].unique():
        sub = enrich_df[enrich_df["model"] == label]
        ax_enrich.plot([t * 100 for t in sub["top_pct"]], sub["fold_enrichment"], marker="o", label=label, color=LABEL_COLORS[label])
    ax_enrich.axhline(1, ls="--", color="gray", lw=0.8)
    ax_enrich.set_xlim(left=0)
    ax_enrich.set_ylim(bottom=0)
    ax_enrich.set_xlabel("Top X% of model score")
    ax_enrich.set_ylabel("Fold enrichment of allelic hits")
    ax_enrich.set_title("B. Allelic-hit enrichment by score percentile", loc="left")
    ax_enrich.legend(fontsize=8)

    ax_table = fig.add_subplot(gs[1, 5:10])
    ax_table.axis("off")
    ax_table.set_title("C. Hit-prioritization summary (each model's own eligible set)", loc="left")
    rows = [[r["model"], f'{r["auroc"]:.3f}', f'{top1_df.loc[r["model"]]:.2f}x'] for _, r in class_df.iterrows()]
    tbl = ax_table.table(cellText=rows, colLabels=["Model", "Hit AUROC", "Top-1% enrichment"], loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1, 2.2)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#e8e8e8")
        elif col == 0:
            cell.set_text_props(color=LABEL_COLORS[rows[row - 1][0]], fontweight="bold")

    fig.suptitle("Abell-style variant-prioritization analysis — cross-model", fontsize=15, y=0.995)
    save_fig(fig, PRIORITIZATION_OUT / "abell_style_combined_panels")
    plt.close(fig)


# ------------------------------------------------------------------ main

def main():
    ensure_dirs()
    PRIORITIZATION_OUT.mkdir(parents=True, exist_ok=True)

    s4, per_variant, locus_rows = load_ground_truth()
    print(f"S4: {len(s4)} rows, {len(per_variant)} unique variants, {per_variant['hit'].sum()} unique-variant hits")
    print(f"Locus rows (valid ENSG): {len(locus_rows)} ({locus_rows['geneID'].nunique()} loci)")

    common = common_coverage_variants()
    common_hits = int(per_variant.set_index("variant_key").loc[list(common & set(per_variant["variant_key"])), "hit"].sum())
    print(f"Common 5-model coverage: {len(common)} variants, {common_hits} hits (restricting all sections A-D to this set)")

    frames = build_frames(per_variant, restrict_to=common)
    for label, df in frames.items():
        print(f"{label}: eligible n={len(df)}, hits={df['hit'].sum()}")

    ks_df = section_a_ks(frames)
    ks_df.to_csv(TABLES / "abell_style_ks_tests.tsv", sep="\t", index=False)

    enrich_df = section_b_enrichment(frames)
    enrich_df.to_csv(TABLES / "abell_style_percentile_enrichment.tsv", sep="\t", index=False)

    class_df = section_c_classification(frames)
    class_df.to_csv(TABLES / "abell_style_classification.tsv", sep="\t", index=False)

    locus_df = section_d_within_locus(frames, locus_rows)
    locus_df.to_csv(TABLES / "abell_style_within_locus.tsv", sep="\t", index=False)

    exact_df = section_f_exact_enformer_reproduction(s4)
    exact_df.to_csv(TABLES / "abell_style_exact_enformer_pc_reproduction.tsv", sep="\t", index=False)

    plot_ecdf_standalone(frames, ks_df)
    plot_enrichment_standalone(enrich_df)
    plot_combined(frames, ks_df, enrich_df, class_df)

    print("\n=== A. KS ===\n", ks_df.to_string(index=False))
    print("\n=== C. Classification ===\n", class_df.to_string(index=False))
    print("\n=== D. Within-locus ===\n", locus_df.to_string(index=False))
    print("\n=== F. Exact Enformer PC reproduction ===\n", exact_df.to_string(index=False))
    print(f"\nWrote figures to {PRIORITIZATION_OUT}")


if __name__ == "__main__":
    main()
