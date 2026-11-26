#!/usr/bin/env python3
"""Experiment 1: direct, expression-independent quantification of predicted non-additivity.

I_igm = P_full - P_add. Per model x gene (300 T4 genes, 421 individuals):
  - within-gene Spearman / Pearson between P_full and P_add across individuals (NOT the across-gene
    correlation of accuracies shown in paper Fig. 4b);
  - magnitude and variation of I; q_g = SD_i(I) / SD_i(P_full) (a relative SD ratio, can exceed 1;
    not variance explained);
  - fraction of individuals with effectively zero I: |I| <= max(numerical floor, 1% of SD_i(P_full));
  - relation to variant burden: common 524-kb window count, SNVs in the model's own window, variants
    per haplotype, same-haplotype (cis) pairs and nearby cis pairs (<= 1 kb, <= 10 kb).
Genes with SD_i(P_full) < 10x the model's numerical floor are flagged and summarised separately.
"""

from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import sys
from pathlib import Path

from scipy.stats import spearmanr  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(_PAPER / "appendix" / "t4_personal_genomes" / "common"))
import t4_data as T  # noqa: E402
from cvreg import rowwise_pearson, rowwise_spearman  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
INK, INK2, GRID = "#1f1f1e", "#5f5e5a", "#e6e5e0"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "font.family": "sans-serif", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})
BURDEN = [  # (column, label)
    ("n_common_snvs_maf_ge_0.05", "Common SNVs, 524-kb TSS window (MAF ≥ 5%)"),
    ("n_variants", "Segregating SNVs in model window"),
    ("mean_variants_per_haplotype", "Mean variants per haplotype in model window"),
    ("mean_cis_pairs", "Mean same-haplotype variant pairs"),
    ("mean_cis_pairs_le10kb", "Mean same-haplotype pairs ≤ 10 kb apart"),
    ("mean_cis_pairs_le1kb", "Mean same-haplotype pairs ≤ 1 kb apart"),
]


def per_gene(t: T.T4, cis_ind: pd.DataFrame) -> pd.DataFrame:
    vc = T.gene_variant_counts()
    cis = T.cis_pair_burden()
    rows = []
    for m in T.MODELS:
        F, A = t.full[m], t.add[m]
        I = F - A
        sd_f, sd_a, sd_i = F.std(1, ddof=1), A.std(1, ddof=1), I.std(1, ddof=1)
        mean_i = I.mean(1)
        thr = np.maximum(T.NUM_FLOOR[m], 0.01 * sd_f)[:, None]
        eff0 = (np.abs(I) <= thr).mean(1)
        fr, ar = F - t.pref[m][:, None], A - t.pref[m][:, None]
        slope = ((fr - fr.mean(1, keepdims=True)) * (ar - ar.mean(1, keepdims=True))).mean(1) / ar.var(1)
        # individual-level: does |I| grow with an individual's own cis burden?
        ci = cis_ind[cis_ind["model"] == m].set_index(["gene_id", "sample_id"])
        tot_var = t.nhap[m].sum(2)
        pairs1 = np.stack([ci.loc[g].loc[t.samples, "cis_pairs_le1kb"].to_numpy() for g in t.genes["gene_id"]])
        pairs_all = np.stack([ci.loc[g].loc[t.samples, "cis_pairs"].to_numpy() for g in t.genes["gene_id"]])
        dev = np.abs(I - np.median(I, 1, keepdims=True))
        d = pd.DataFrame({
            "model": m, "gene_id": t.genes["gene_id"], "gene_symbol": t.genes["gene_symbol"],
            "burden_quartile": t.genes["burden_quartile"],
            "n_common_snvs_maf_ge_0.05": t.genes["n_common_snvs_maf_ge_0.05"],
            "spearman_full_add_within_gene": rowwise_spearman(F, A),
            "pearson_full_add_within_gene": rowwise_pearson(F, A),
            "sd_full": sd_f, "sd_add": sd_a, "sd_I": sd_i, "mean_I": mean_i,
            "median_abs_I": np.median(np.abs(I), 1), "max_abs_I": np.abs(I).max(1),
            "q_g": sd_i / sd_f, "sd_I_over_sd_add": sd_i / sd_a, "abs_mean_I_over_sd_full": np.abs(mean_i) / sd_f,
            "slope_full_on_add": slope,
            "frac_individuals_effectively_zero_I": eff0,
            "low_variance_gene": T.low_variance_mask(t, m),
            "ind_spearman_absdev_I_vs_total_variants": rowwise_spearman(dev, tot_var.astype(float)),
            "ind_spearman_absdev_I_vs_cis_pairs": rowwise_spearman(dev, pairs_all.astype(float)),
            "ind_spearman_absdev_I_vs_cis_pairs_le1kb": rowwise_spearman(dev, pairs1.astype(float)),
        })
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    out = out.merge(vc, on=["model", "gene_id"], how="left").merge(cis, on=["model", "gene_id"], how="left")
    return out


def summarise(pg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in T.MODELS:
        for subset, d in [("all 300 genes", pg[pg["model"] == m]),
                          ("excluding low-variance genes", pg[(pg["model"] == m) & ~pg["low_variance_gene"]])]:
            if d.empty:
                continue
            q = d["q_g"]
            r = {"model": T.LABEL[m], "gene_subset": subset, "n_genes": len(d),
                 "n_low_variance_genes": int(d["low_variance_gene"].sum())}
            for c, nm in [("spearman_full_add_within_gene", "within_spearman"), ("pearson_full_add_within_gene", "within_pearson"),
                          ("q_g", "q_g"), ("abs_mean_I_over_sd_full", "abs_mean_I_over_sd_full"),
                          ("slope_full_on_add", "slope_full_on_add"), ("frac_individuals_effectively_zero_I", "frac_eff_zero_I"),
                          ("median_abs_I", "median_abs_I"), ("sd_I", "sd_I")]:
                r[f"{nm}_median"] = d[c].median()
                r[f"{nm}_q25"] = d[c].quantile(0.25)
                r[f"{nm}_q75"] = d[c].quantile(0.75)
            for thr in (0.01, 0.1, 0.25, 0.5, 1.0):
                r[f"pct_genes_q_gt_{thr}"] = (q > thr).mean() * 100
            r["pct_genes_within_spearman_lt_0.9"] = (d["spearman_full_add_within_gene"] < 0.9).mean() * 100
            r["pct_genes_majority_effectively_zero"] = (d["frac_individuals_effectively_zero_I"] > 0.5).mean() * 100
            for c, _ in BURDEN:
                x = d[[c, "q_g"]].dropna()
                rho, p = spearmanr(x[c], x["q_g"])
                r[f"spearman_q_vs_{c}"] = rho
                r[f"p_q_vs_{c}"] = p
            for c in ["ind_spearman_absdev_I_vs_total_variants", "ind_spearman_absdev_I_vs_cis_pairs",
                      "ind_spearman_absdev_I_vs_cis_pairs_le1kb"]:
                r[f"median_{c}"] = d[c].median()
            rows.append(r)
    return pd.DataFrame(rows)


def fig_scatter(t: T.T4, pg: pd.DataFrame) -> pd.DataFrame:
    """Example genes at the 10th / 50th / 90th percentile of q_g (non-low-variance genes); descriptive only."""
    fig, axes = plt.subplots(5, 3, figsize=(7.2, 11.2))
    picks = []
    for i, m in enumerate(T.MODELS):
        d = pg[(pg["model"] == m) & ~pg["low_variance_gene"]].sort_values("q_g").reset_index(drop=True)
        for j, pct in enumerate((10, 50, 90)):
            row = d.iloc[int(round(pct / 100 * (len(d) - 1)))]
            gi = int(np.flatnonzero(t.genes["gene_id"] == row["gene_id"])[0])
            a = t.add[m][gi] - t.pref[m][gi]
            f = t.full[m][gi] - t.pref[m][gi]
            mx = max(np.abs(a).max(), np.abs(f).max())
            k = int(np.floor(np.log10(mx))) if mx < 0.1 else 0
            a, f = a / 10.0 ** k, f / 10.0 ** k
            unit = f" (×10^{k})" if k else ""
            ax = axes[i, j]
            lo, hi = min(a.min(), f.min()), max(a.max(), f.max())
            pad = 0.05 * (hi - lo)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK2, lw=0.8, ls="--", zorder=1)
            ax.scatter(a, f, s=9, color=T.COLOR[m], alpha=0.55, linewidths=0, zorder=2)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(labelsize=7)
            ax.set_title(f"{row['gene_symbol']}  ({pct}th pct of q){unit}\nq = {row['q_g']:.3f}   ρ(full, add) = "
                         f"{row['spearman_full_add_within_gene']:.3f}", fontsize=7.5, color=INK)
            if j == 0:
                ax.set_ylabel(f"{T.LABEL[m]}\nfull − P_ref", fontsize=8.5)
            if i == 4:
                ax.set_xlabel("additive − P_ref", fontsize=8.5)
            picks.append({"model": m, "percentile": pct, "gene_id": row["gene_id"], "gene_symbol": row["gene_symbol"],
                          "q_g": row["q_g"]})
    fig.suptitle("Full vs additive predictions across 421 individuals (one point per individual)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figures/exp1_full_vs_additive_scatter.{ext}")
    plt.close(fig)
    return pd.DataFrame(picks)


def fig_q_distribution(pg: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    rng = np.random.default_rng(13)
    for k, m in enumerate(T.MODELS):
        d = pg[pg["model"] == m]
        y0 = len(T.MODELS) - k
        ok = d[~d["low_variance_gene"]]
        lv = d[d["low_variance_gene"]]
        x = np.log10(ok["q_g"])
        ax.boxplot([x], positions=[y0], vert=False, widths=0.5, showfliers=False, manage_ticks=False,
                   medianprops={"color": INK, "lw": 1.4}, boxprops={"color": INK2, "lw": 0.8},
                   whiskerprops={"color": INK2, "lw": 0.8}, capprops={"color": INK2, "lw": 0.8})
        ax.scatter(x, y0 + rng.uniform(-0.18, 0.18, len(x)), s=8, color=T.COLOR[m], alpha=0.6, linewidths=0, zorder=3)
        if len(lv):
            ax.scatter(np.log10(lv["q_g"]), y0 + rng.uniform(-0.18, 0.18, len(lv)), s=12, facecolors="none",
                       edgecolors=INK2, linewidths=0.7, zorder=3,
                       label="SD(P_full) < 10× numerical floor" if k == len(T.MODELS) - 1 else None)
        ax.text(1.01, y0, f"median {ok['q_g'].median():.3f}", transform=ax.get_yaxis_transform(), va="center",
                fontsize=8, color=INK)
    for v in (-2, -1, 0):
        ax.axvline(v, color=GRID, lw=0.8, zorder=0)
    ax.set_yticks(range(len(T.MODELS), 0, -1))
    ax.set_yticklabels([T.LABEL[m] for m in T.MODELS])
    ax.set_xticks([-3, -2, -1, 0, 1])
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1", "10"])
    ax.set_xlabel("q_g = SD_i(full − additive) / SD_i(full)   (log scale; relative SD ratio, not variance explained)")
    ax.legend(loc="lower left", frameon=False, fontsize=7.5)
    ax.set_title("Predicted non-additivity per gene (300 genes)", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figures/exp1_q_distribution.{ext}")
    plt.close(fig)


def fig_q_vs_burden(pg: pd.DataFrame) -> None:
    cols = [BURDEN[0], BURDEN[2], BURDEN[5]]
    fig, axes = plt.subplots(len(cols), 5, figsize=(11, 6.6), sharey="row")
    for i, (c, lab) in enumerate(cols):
        for j, m in enumerate(T.MODELS):
            ax = axes[i, j]
            d = pg[(pg["model"] == m) & ~pg["low_variance_gene"]]
            x = d[c].to_numpy(float)
            xs = np.log10(x + 1)
            ax.scatter(xs, np.log10(d["q_g"]), s=6, color=T.COLOR[m], alpha=0.55, linewidths=0)
            rho, p = spearmanr(x, d["q_g"])
            ax.text(0.03, 0.97, f"ρ = {rho:.2f}\np = {p:.1g}", transform=ax.transAxes, va="top", fontsize=7.5, color=INK)
            ax.grid(color=GRID, lw=0.6)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(T.LABEL[m], fontsize=9.5, color=INK)
            if j == 0:
                ax.set_ylabel("log10 q_g", fontsize=8)
            if j == 2:
                ax.set_xlabel(f"log10(1 + {lab[0].lower() + lab[1:]})", fontsize=8.5)
    fig.suptitle("Predicted non-additivity vs variant burden (low-variance genes excluded; Spearman ρ)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figures/exp1_q_vs_burden.{ext}")
    plt.close(fig)


def main() -> None:
    t = T.load()
    cis_ind = pd.read_csv(T.BASE / "common/results/per_individual_cis_pair_burden.tsv.gz", sep="\t")
    pg = per_gene(t, cis_ind)
    pg.to_csv(OUT / "results/exp1_per_gene_direct_nonadditivity.csv", index=False)
    sm = summarise(pg)
    sm.to_csv(OUT / "results/exp1_summary_by_model.csv", index=False)
    # q by burden quartile (common 524-kb window)
    bq = (pg[~pg["low_variance_gene"]].groupby(["model", "burden_quartile"])
          .agg(n=("q_g", "size"), q_median=("q_g", "median"), within_spearman_median=("spearman_full_add_within_gene", "median"))
          .reset_index())
    bq.to_csv(OUT / "results/exp1_q_by_burden_quartile.csv", index=False)
    picks = fig_scatter(t, pg)
    picks.to_csv(OUT / "results/exp1_scatter_example_genes.csv", index=False)
    fig_q_distribution(pg)
    fig_q_vs_burden(pg)
    with pd.option_context("display.width", 250, "display.max_columns", 80):
        print(sm.T.to_string())
        print(bq.to_string())


if __name__ == "__main__":
    main()
