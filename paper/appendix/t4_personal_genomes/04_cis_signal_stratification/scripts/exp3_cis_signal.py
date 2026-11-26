#!/usr/bin/env python3
"""Experiment 3: does the lack of compositional gain persist in genes with stronger cis-genetic signal?

Gene-level cis-signal measures (none uses the genomic sequence models' performance):
  1. PrediXcan held-out predictability (PRIMARY): Huang et al.'s elastic-net predictions from common SNVs
     within 98.3 kb of the TSS, produced on held-out individuals (10-fold). Held-out Pearson r with the
     same GEUVADIS expression -> out-of-sample cis predictability. Caveat: the penalty was tuned by CV on the
     full cohort, so mild optimism is possible.
  2. GTEx v8 LCL eQTL (INDEPENDENT cohort, n = 147 donors): eGene q < 0.05; |log2 aFC| and TSS distance of the
     lead eQTL.
Prespecified subsets (fixed before looking at stratified results):
  PrediXcan r tertiles; GTEx eGene q < 0.05 vs not; GTEx |log2 aFC| tertiles; GTEx LCL lead eQTL <= 20 kb vs
  > 20 kb from the TSS (Huang et al.'s threshold).
Per subset x model: T4 metrics (median rho_full, rho_add, delta rho, % delta rho > 0), Exp 1 q_g and Exp 2
dR2_CV, with gene-bootstrap 95% CIs (2,000) and bootstrap CIs for top-minus-bottom differences.
Strong cis-eQTL evidence is not evidence of biological epistasis.
"""

from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import sys
from pathlib import Path

from scipy.stats import mannwhitneyu, spearmanr  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(_PAPER / "appendix" / "t4_personal_genomes" / "common"))
import t4_data as T  # noqa: E402
from cvreg import rowwise_pearson, rowwise_spearman  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
BASE = T.BASE
N_BOOT, SEED = 2000, 2026
INK, INK2, GRID = "#1f1f1e", "#5f5e5a", "#e6e5e0"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "font.family": "sans-serif", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})
METRICS = [  # (column, label)
    ("rho_full", "median ρ_full"), ("rho_add", "median ρ_add"), ("delta_rho", "median Δρ"),
    ("delta_rho_pos", "% genes Δρ > 0"), ("q_g", "median q_g"), ("delta_r2_cv", "median ΔR²_CV"),
    ("abs_rho_full", "median |ρ_full|"), ("r2_cv_A", "median R²_CV(A)"),
]


def cis_signal(t: T.T4) -> pd.DataFrame:
    g = t.genes[["gene_id", "gene_symbol"]].copy()
    key = g["gene_symbol"].str.lower()
    # 1. PrediXcan held-out predictions
    px = pd.read_csv(T.SG / "source_repo/predictions/predixcan_197KB_sample_preds.csv", index_col=0)
    P = px.loc[t.samples, key].to_numpy(float).T
    g["predixcan_heldout_pearson"] = rowwise_pearson(P, t.y)
    g["predixcan_heldout_spearman"] = rowwise_spearman(P, t.y)
    g["predixcan_heldout_r2_pearson"] = np.clip(g["predixcan_heldout_pearson"], 0, None) ** 2
    # 2. GTEx v8 LCL
    gt = pd.read_csv(BASE / "external/gtex_v8/Cells_EBV-transformed_lymphocytes.v8.egenes.txt.gz", sep="\t")
    gt["gene_id"] = gt["gene_id"].str.split(".").str[0]
    gt = gt.drop_duplicates("gene_id").set_index("gene_id")
    g["gtex_lcl_tested"] = g["gene_id"].isin(gt.index)
    g["gtex_lcl_qval"] = g["gene_id"].map(gt["qval"])
    g["gtex_lcl_egene"] = g["gtex_lcl_qval"] < 0.05
    g["gtex_lcl_abs_log2_afc"] = g["gene_id"].map(gt["log2_aFC"]).abs()
    g["gtex_lcl_abs_tss_distance"] = g["gene_id"].map(gt["tss_distance"]).abs()
    return g


def tertile(x: pd.Series) -> pd.Series:
    return pd.qcut(x, 3, labels=["low", "mid", "high"])


def subsets(sig: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
    """(family, level, boolean mask over the 300 genes)."""
    out = [("all", "all 300 genes", pd.Series(True, index=sig.index))]
    fam = [
        ("PrediXcan held-out r tertile [primary]", tertile(sig["predixcan_heldout_pearson"])),
        ("GTEx LCL |log2 aFC| tertile [independent]", tertile(sig["gtex_lcl_abs_log2_afc"])),
    ]
    for name, lev in fam:
        for L in ["low", "mid", "high"]:
            out.append((name, L, lev == L))
    out.append(("GTEx LCL eGene q < 0.05 [independent]", "no", sig["gtex_lcl_tested"] & ~sig["gtex_lcl_egene"]))
    out.append(("GTEx LCL eGene q < 0.05 [independent]", "yes", sig["gtex_lcl_egene"].fillna(False).astype(bool)))
    out.append(("GTEx LCL lead-eQTL distance [independent]", "distal > 20 kb", sig["gtex_lcl_abs_tss_distance"] > 20_000))
    out.append(("GTEx LCL lead-eQTL distance [independent]", "proximal ≤ 20 kb", sig["gtex_lcl_abs_tss_distance"] <= 20_000))
    return out


def stat(col: str, d: pd.DataFrame) -> float:
    if col == "delta_rho_pos":
        return float((d["delta_rho"] > 0).mean() * 100)
    return float(d[col].median())


def boot(col: str, d: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    v = (d["delta_rho"].to_numpy() > 0) * 100.0 if col == "delta_rho_pos" else d[col].to_numpy()
    f = np.mean if col == "delta_rho_pos" else np.median
    return f(v[idx], axis=1)


def main() -> None:
    t = T.load()
    sig = cis_signal(t)
    sig.to_csv(OUT / "results/exp3_gene_cis_signal.csv", index=False)
    summ = pd.read_csv(T.SG / "pilot_results/final/all5_gene_summary.tsv", sep="\t")
    e1 = pd.read_csv(BASE / "02_direct_nonadditivity/results/exp1_per_gene_direct_nonadditivity.csv")
    e2 = pd.read_csv(BASE / "03_incremental_value/results/exp2_per_gene_cv_performance.csv")
    e2["model"] = e2["model"].map({v: k for k, v in T.LABEL.items()})
    rng = np.random.default_rng(SEED)
    rows, diffs, assoc = [], [], []
    sub = subsets(sig.set_index(sig.index))
    for m in T.MODELS:
        d = (sig.merge(summ[summ["model"] == m][["gene_id", "rho_full", "rho_add", "delta_rho"]], on="gene_id")
             .merge(e1[e1["model"] == m][["gene_id", "q_g", "low_variance_gene"]], on="gene_id")
             .merge(e2[e2["model"] == m][["gene_id", "delta_r2_cv", "r2_cv_A", "perm_p_gene"]], on="gene_id"))
        assert len(d) == 300
        d["abs_rho_full"] = d["rho_full"].abs()
        d.index = sig.index
        boots = {}
        for fam, lev, mask in sub:
            dd = d[mask.reindex(d.index).fillna(False).astype(bool)]
            r = {"model": T.LABEL[m], "family": fam, "level": lev, "n_genes": len(dd)}
            for col, _ in METRICS:
                b = boot(col, dd, rng)
                boots[(fam, lev, col)] = b
                r[col] = stat(col, dd)
                r[f"{col}_ci_lo"], r[f"{col}_ci_hi"] = np.quantile(b, [0.025, 0.975])
            r["pct_genes_perm_p_lt_0.05"] = float((dd["perm_p_gene"] < 0.05).mean() * 100)
            rows.append(r)
        # top-minus-bottom contrasts
        for fam, hi, lo in [("PrediXcan held-out r tertile [primary]", "high", "low"),
                            ("GTEx LCL |log2 aFC| tertile [independent]", "high", "low"),
                            ("GTEx LCL eGene q < 0.05 [independent]", "yes", "no"),
                            ("GTEx LCL lead-eQTL distance [independent]", "proximal ≤ 20 kb", "distal > 20 kb")]:
            mh = dict((l, mk) for f, l, mk in sub if f == fam)
            for col, lab in METRICS:
                bd = boots[(fam, hi, col)] - boots[(fam, lo, col)]
                dh, dl = d[mh[hi]], d[mh[lo]]
                if col == "delta_rho_pos":
                    pval = np.nan
                else:
                    pval = mannwhitneyu(dh[col], dl[col]).pvalue
                diffs.append({"model": T.LABEL[m], "family": fam, "contrast": f"{hi} minus {lo}", "metric": col,
                              "difference": stat(col, dh) - stat(col, dl),
                              "ci_lo": float(np.quantile(bd, 0.025)), "ci_hi": float(np.quantile(bd, 0.975)),
                              "mannwhitney_p": pval, "n_hi": len(dh), "n_lo": len(dl)})
        # continuous associations across genes
        for scol in ["predixcan_heldout_pearson", "gtex_lcl_abs_log2_afc"]:
            for col in ["rho_full", "abs_rho_full", "delta_rho", "q_g", "delta_r2_cv", "r2_cv_A"]:
                x = d[[scol, col]].dropna()
                rho, p = spearmanr(x[scol], x[col])
                bi = rng.integers(0, len(x), size=(N_BOOT, len(x)))
                bs = [spearmanr(x[scol].to_numpy()[i], x[col].to_numpy()[i])[0] for i in bi[:500]]
                assoc.append({"model": T.LABEL[m], "cis_signal": scol, "metric": col, "n_genes": len(x),
                              "spearman": rho, "p": p, "ci_lo": np.quantile(bs, 0.025), "ci_hi": np.quantile(bs, 0.975)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results/exp3_t4_by_cis_signal_subset.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT / "results/exp3_subset_contrasts.csv", index=False)
    pd.DataFrame(assoc).to_csv(OUT / "results/exp3_cis_signal_associations.csv", index=False)
    figure(res)
    figure_scatter(sig, summ)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 400):
        print(res[["model", "family", "level", "n_genes", "rho_full", "delta_rho", "delta_rho_pos", "q_g", "delta_r2_cv"]].to_string())
        print(pd.DataFrame(diffs).query("metric in ['rho_full','delta_rho','delta_r2_cv','q_g']").to_string())


def figure(res: pd.DataFrame) -> None:
    order = [("all", "all 300 genes")]
    for fam in ["PrediXcan held-out r tertile [primary]", "GTEx LCL eGene q < 0.05 [independent]",
                "GTEx LCL |log2 aFC| tertile [independent]",
                "GTEx LCL lead-eQTL distance [independent]"]:
        for lev in res[res["family"] == fam]["level"].drop_duplicates():
            order.append((fam, lev))
    cols = [("rho_full", "median ρ_full (zero-shot)"), ("delta_rho", "median Δρ (full − additive)"),
            ("delta_r2_cv", "median ΔR²_CV (A+I vs A)")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 7.6), sharey=True)
    ypos = np.arange(len(order))[::-1].astype(float)
    off = np.linspace(-0.3, 0.3, len(T.MODELS))
    for ax, (c, lab) in zip(axes, cols):
        for k, m in enumerate(T.MODELS):
            sub = res[res["model"] == T.LABEL[m]].set_index(["family", "level"])
            vals = [sub.loc[o] for o in order]
            y = ypos + off[k]
            ax.errorbar([v[c] for v in vals], y,
                        xerr=[[v[c] - v[f"{c}_ci_lo"] for v in vals], [v[f"{c}_ci_hi"] - v[c] for v in vals]],
                        fmt="o", ms=3.5, color=T.COLOR[m], ecolor=T.COLOR[m], elinewidth=0.9, capsize=0,
                        label=T.LABEL[m])
        ax.axvline(0, color=INK2, lw=0.8, ls="--")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_xlabel(lab, fontsize=8.5)
        ax.tick_params(labelsize=7.5)
    labels = [f"{f.split(' [')[0]}: {l}" if f != "all" else l for f, l in order]
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(labels, fontsize=7.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.955))
    for yy in ypos[:-1] + 0.5:
        for ax in axes:
            ax.axhline(yy, color="#f2f1ee", lw=0.5, zorder=0)
    fig.suptitle("T4 by cis-genetic signal (gene-bootstrap 95% CIs; subsets prespecified, model-blind)",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figures/exp3_t4_by_cis_signal.{ext}")
    plt.close(fig)


def figure_scatter(sig: pd.DataFrame, summ: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.8), sharey=True)
    for ax, m in zip(axes, T.MODELS):
        d = sig.merge(summ[summ["model"] == m][["gene_id", "rho_full"]], on="gene_id")
        ax.scatter(d["predixcan_heldout_pearson"], d["rho_full"], s=7, color=T.COLOR[m], alpha=0.6, linewidths=0)
        rho, p = spearmanr(d["predixcan_heldout_pearson"], d["rho_full"])
        ax.text(0.03, 0.97, f"ρ = {rho:.2f}, p = {p:.1g}", transform=ax.transAxes, va="top", fontsize=7.5, color=INK)
        ax.axhline(0, color=INK2, lw=0.7, ls="--")
        ax.set_title(T.LABEL[m], fontsize=9.5, color=INK)
        ax.set_xlabel("PrediXcan held-out r", fontsize=8)
        ax.grid(color=GRID, lw=0.6)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("zero-shot ρ_full", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figures/exp3_rho_full_vs_predixcan.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
