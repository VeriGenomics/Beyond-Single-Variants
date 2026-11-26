#!/usr/bin/env python3
"""Build Figure 6: personal-genome directionality and composition tests.

The primary input is the five-model result table, restricted here to a fixed
300-gene subset drawn without performance information from the 389 evaluable
confirmatory genes shared by every model. Optional *external,
out-of-sample* linear-probe results can be supplied with --probe-tsv; this
script deliberately does not fit a probe to the evaluation outcomes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "pilot_results/final/all5_gene_summary.tsv"
DEFAULT_GENE_SET = ROOT / "pilot_results/final/figure6_common_300_genes.tsv"
DEFAULT_OUTDIR = ROOT / "pilot_results/figures_personal_genome"
MODELS = ["nt", "evo2", "alphagenome", "enformer", "borzoi"]
LABELS = {
    "nt": "NT", "evo2": "Evo2", "alphagenome": "AlphaGenome",
    "enformer": "Enformer", "borzoi": "Borzoi",
}
COLORS = {
    "nt": "#AA3377", "evo2": "#CCBB44", "alphagenome": "#228833",
    "enformer": "#4477AA", "borzoi": "#EE6677",
}
RNG_SEED = 2026
N_BOOT = 10_000


plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--gene-set", type=Path, default=DEFAULT_GENE_SET)
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    ap.add_argument(
        "--probe-tsv",
        type=Path,
        default=None,
        help=(
            "Optional out-of-sample probe results with columns model, gene_id, "
            "rho_probe. Rows are joined to the same confirmatory gene set."
        ),
    )
    return ap.parse_args()


def validate_input(df: pd.DataFrame) -> None:
    required = {
        "model", "gene_id", "n_individuals", "rho_full", "rho_add",
        "delta_rho", "corr_full_add", "n_variants",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}")
    found = set(df["model"])
    if found != set(MODELS):
        raise ValueError(f"Expected exactly {MODELS}; found {sorted(found)}")
    counts = df.groupby("model")["gene_id"].nunique().to_dict()
    if any(counts.get(m) != 300 for m in MODELS):
        raise ValueError(f"Expected 300 unique genes/model; found {counts}")
    gene_sets = [set(df.loc[df["model"] == m, "gene_id"]) for m in MODELS]
    if len(set.intersection(*gene_sets)) != 300 or len(set.union(*gene_sets)) != 300:
        raise ValueError("The five models do not share exactly the same 300 genes")


def load_probe(path: Path | None, genes: set[str]) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame(columns=["model", "gene_id", "rho_probe"])
    probe = pd.read_csv(path, sep="\t")
    required = {"model", "gene_id", "rho_probe"}
    missing = required - set(probe.columns)
    if missing:
        raise ValueError(f"Probe table is missing columns: {sorted(missing)}")
    probe = probe[probe["model"].isin(MODELS) & probe["gene_id"].isin(genes)].copy()
    if probe.duplicated(["model", "gene_id"]).any():
        raise ValueError("Probe table has duplicate (model, gene_id) rows")
    probe["rho_probe"] = pd.to_numeric(probe["rho_probe"], errors="coerce")
    return probe


def half_violin(ax, values: np.ndarray, position: float, color: str, rng: np.random.Generator) -> None:
    parts = ax.violinplot(
        [values], positions=[position], vert=False, widths=0.72,
        showmeans=False, showmedians=False, showextrema=False,
    )
    body = parts["bodies"][0]
    body.set_facecolor(color)
    body.set_edgecolor("none")
    body.set_alpha(0.38)
    # Keep the upper half only; points occupy the lower half (raincloud style).
    verts = body.get_paths()[0].vertices
    verts[:, 1] = np.maximum(verts[:, 1], position)
    jitter = rng.uniform(-0.27, -0.06, size=len(values))
    ax.scatter(values, position + jitter, s=7, alpha=0.34, color=color, linewidths=0, rasterized=True)
    median = float(np.median(values))
    ax.plot([median, median], [position - 0.31, position + 0.31], color="black", lw=1.5, zorder=5)


def panel_a(ax, df: pd.DataFrame, probe: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    categories: list[tuple[str, str, str, np.ndarray]] = []
    for model in MODELS:
        zero = df.loc[df["model"] == model, "rho_full"].dropna().to_numpy()
        categories.append((model, "zero-shot", f"{LABELS[model]}\nzero-shot", zero))
        p = probe.loc[probe["model"] == model, "rho_probe"].dropna().to_numpy()
        if len(p):
            categories.append((model, "linear probe", f"{LABELS[model]}\nlinear probe", p))

    positions = np.arange(len(categories), 0, -1)
    for pos, (model, mode, label, values) in zip(positions, categories):
        half_violin(ax, values, pos, COLORS[model], rng)
        med = float(np.median(values))
        frac_neg = float(np.mean(values < 0))
        ax.text(
            1.02, pos, f"median r = {med:.3f}\nnegative = {100 * frac_neg:.1f}%  (n={len(values)})",
            transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=9, clip_on=False,
        )
        rows.append(
            {"panel": "a", "model": model, "prediction": mode, "n_genes": len(values),
             "median_r": med, "fraction_negative": frac_neg}
        )

    ax.axvline(0, color="#666666", lw=0.9, ls="--", zorder=0)
    ax.set_yticks(positions)
    ax.set_yticklabels([x[2] for x in categories])
    all_values = np.concatenate([x[3] for x in categories])
    pad = 0.025
    ax.set_xlim(float(all_values.min()) - pad, float(all_values.max()) + pad)
    ax.set_xlabel("Per-gene Spearman r (predicted vs. measured expression across individuals)")
    ax.set_title("A   Directionality across personal genomes", loc="left", fontweight="bold", fontsize=13)
    ax.grid(axis="x", color="#E6E6E6", lw=0.6)
    return pd.DataFrame(rows)


def panel_b(axes: list, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    valid = df.dropna(subset=["rho_add", "rho_full"])
    lo = float(valid[["rho_add", "rho_full"]].min().min()) - 0.025
    hi = float(valid[["rho_add", "rho_full"]].max().max()) + 0.025
    for ax, model in zip(axes, MODELS):
        sub = valid[valid["model"] == model]
        ax.plot([lo, hi], [lo, hi], color="#333333", lw=1, ls="--", zorder=0)
        ax.scatter(
            sub["rho_add"], sub["rho_full"], s=11, alpha=0.34,
            color=COLORS[model], linewidths=0, rasterized=True,
        )
        agreement, p = spearmanr(sub["rho_add"], sub["rho_full"])
        mae = float(np.median(np.abs(sub["rho_full"] - sub["rho_add"])))
        rows.append(
            {"panel": "b", "model": model, "n_genes": len(sub),
             "spearman_full_vs_add": agreement, "spearman_p": p,
             "median_abs_delta_r": mae, "median_delta_r": float(sub["delta_rho"].median())}
        )
        ax.axhline(0, color="#BBBBBB", lw=0.6)
        ax.axvline(0, color="#BBBBBB", lw=0.6)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(LABELS[model], color=COLORS[model], fontweight="bold", fontsize=11.5)
        ax.set_xlabel("Additive r")
        ax.text(
            0.04, 0.96, f"rho={agreement:.2f}\nmedian |delta r|={mae:.3f}\nn={len(sub)}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.2,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5},
        )
    axes[0].set_ylabel("Full-sequence r")
    return pd.DataFrame(rows)


def bootstrap_median_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    draws = rng.choice(values, size=(N_BOOT, len(values)), replace=True)
    medians = np.median(draws, axis=1)
    return float(np.quantile(medians, 0.025)), float(np.quantile(medians, 0.975))


def panel_c(ax, df: pd.DataFrame, common: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    bin_rows = []
    trend_rows = []
    burden_col = "n_common_snvs_maf_ge_0.05"
    if common["gene_id"].nunique() != 300 or len(common) != 300:
        raise ValueError("Selected common-variant table must contain exactly 300 unique genes")
    common = common[
        ["gene_id", burden_col, "burden_quartile", "stratum_min_common_snvs", "stratum_max_common_snvs"]
    ].copy()
    # One shared, pre-registered stratification: 75 selected genes in each source-candidate quartile.
    common["burden_bin"] = common["burden_quartile"] - 1
    edges = common.groupby("burden_bin", observed=True).agg(
        min=("stratum_min_common_snvs", "first"),
        max=("stratum_max_common_snvs", "first"),
        median=(burden_col, "median"),
        size=(burden_col, "size"),
    )
    merged = df.merge(common, on="gene_id", how="left", validate="many_to_one")
    positions = np.arange(1, 5)
    offsets = np.linspace(-0.30, 0.30, len(MODELS))
    width = 0.12
    for offset, model in zip(offsets, MODELS):
        sub = merged.loc[merged["model"] == model].dropna(subset=["rho_full", burden_col]).copy()
        box_data = []
        for bin_index in range(4):
            group = sub[sub["burden_bin"] == bin_index]
            values = group["rho_full"].to_numpy()
            box_data.append(values)
            bin_rows.append(
                {"panel": "c", "model": model, "bin": bin_index + 1, "n_genes": len(group),
                 "common_variant_min": int(edges.loc[bin_index, "min"]),
                 "common_variant_median": float(edges.loc[bin_index, "median"]),
                 "common_variant_max": int(edges.loc[bin_index, "max"]),
                 "median_r": float(np.median(values))}
            )
        bp = ax.boxplot(
            box_data, positions=positions + offset, widths=width, patch_artist=True,
            showfliers=False, manage_ticks=False,
            medianprops={"color": "black", "linewidth": 1},
            whiskerprops={"color": COLORS[model], "linewidth": 0.8},
            capprops={"color": COLORS[model], "linewidth": 0.8},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(COLORS[model])
            patch.set_edgecolor(COLORS[model])
            patch.set_alpha(0.65)
        rho, p = spearmanr(sub[burden_col], sub["rho_full"])
        trend_rows.append(
            {"panel": "c", "model": model, "n_genes": len(sub),
             "spearman_burden_vs_r": rho, "spearman_p": p}
        )
    ax.axhline(0, color="#666666", lw=0.8, ls="--")
    labels = [f"Q{i + 1}\n{int(row['min'])}-{int(row['max'])}" for i, (_, row) in enumerate(edges.iterrows())]
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Common SNVs per unified 524,288-bp gene window (MAF ≥ 5%)")
    ax.set_ylabel("Per-gene Spearman r")
    ax.set_title("C   Performance vs. compositional complexity", loc="left", fontweight="bold", fontsize=13)
    ax.grid(axis="y", color="#E6E6E6", lw=0.6)
    handles = [plt.Line2D([0], [0], color=COLORS[m], lw=7, alpha=0.65) for m in MODELS]
    ax.legend(
        handles, [LABELS[m] for m in MODELS], frameon=False, fontsize=10,
        ncol=1, loc="center left", bbox_to_anchor=(1.01, 0.5), borderaxespad=0,
    )
    return pd.DataFrame(bin_rows), pd.DataFrame(trend_rows)


def write_notes(outdir: Path, probe_supplied: bool, n_individuals: list[int]) -> None:
    probe_note = (
        "External out-of-sample probe correlations were supplied and plotted."
        if probe_supplied
        else "No linear-probe prediction table was present. Panel (a) therefore shows the five "
             "zero-shot model outputs only and explicitly marks the probe as unavailable. The script "
             "does not fit a probe on the evaluation outcomes because that would leak the test labels."
    )
    text = f"""# Figure 6 — personal-genome performance and composition

Inputs: `pilot_results/final/all5_gene_summary.tsv` (restricted to `confirmatory_400`),
`pilot_results/final/confirmatory_400_common_variants.tsv`, and the fixed
`pilot_results/final/figure6_common_300_genes.tsv` manifest.

- Cohort: {', '.join(map(str, n_individuals))} individuals per gene (the available benchmark uses 421, not 344).
- Gene set: the exact same 300 genes are used for all five models. They were selected without using performance: from the 389 five-model-evaluable genes, common-SNV burden quartiles were defined once and 75 genes/quartile were selected by a fixed SHA-256 rank (seed 2026).
- Panel a: per-gene cross-individual Spearman correlation for full personal-sequence predictions. Each point is one gene; median and fraction with r < 0 are printed beside each distribution. {probe_note}
- Panel b: one additive-reconstruction r versus full-sequence r scatter per model, each with y=x. The statistics table reports full/additive agreement and median absolute delta-r.
- Panel c: one model-independent complexity measure is used for every model: the number of biallelic SNVs with cohort MAF >= 5% in the canonical 524,288-bp TSS-centered window. The same 300 genes and four 75-gene burden strata are used for every model, with performance shown as side-by-side box plots.
- Random seed: {RNG_SEED}.

To add real probe results, run with `--probe-tsv PATH`; PATH must contain `model`, `gene_id`, and `rho_probe`, with probe performance computed out of sample.
"""
    (outdir / "figure_6_personal_genome_README.md").write_text(text)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input, sep="\t")
    if "set" not in df.columns:
        raise ValueError("Five-model input must contain the 'set' column")
    df = df.loc[df["set"] == "confirmatory_400"].copy()
    gene_set = pd.read_csv(args.gene_set, sep="\t")
    if len(gene_set) != 300 or gene_set["gene_id"].nunique() != 300:
        raise ValueError("Gene-set manifest must contain exactly 300 unique genes")
    df = df[df["gene_id"].isin(gene_set["gene_id"])].copy()
    validate_input(df)
    probe = load_probe(args.probe_tsv, set(df["gene_id"]))
    common = gene_set.copy()

    fig = plt.figure(figsize=(14.5, 10.2), dpi=180)
    grid = fig.add_gridspec(3, 5, height_ratios=[1.02, 0.88, 0.90], hspace=0.34, wspace=0.34)
    ax_a = fig.add_subplot(grid[0, :])
    axes_b = [fig.add_subplot(grid[1, i]) for i in range(5)]
    ax_c = fig.add_subplot(grid[2, :])

    stats_a = panel_a(ax_a, df, probe)
    stats_b = panel_b(axes_b, df)
    b_heading_y = axes_b[0].get_position().y1 + 0.055
    fig.text(0.10, b_heading_y, "B   Full haplotype vs. additive reconstruction", fontweight="bold", fontsize=13)
    bins_c, stats_c = panel_c(ax_c, df, common)
    fig.subplots_adjust(left=0.10, right=0.82, top=0.97, bottom=0.08)

    stem = args.outdir / "figure_6_personal_genome"
    fig.savefig(str(stem) + ".pdf", bbox_inches="tight")
    fig.savefig(str(stem) + ".png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    pd.concat([stats_a, stats_b, stats_c], ignore_index=True, sort=False).to_csv(
        args.outdir / "figure_6_personal_genome_stats.tsv", sep="\t", index=False
    )
    bins_c.to_csv(args.outdir / "figure_6_personal_genome_panel_c_bins.tsv", sep="\t", index=False)
    write_notes(args.outdir, not probe.empty, sorted(df["n_individuals"].dropna().astype(int).unique()))
    print(f"Wrote {stem}.pdf/.png and companion tables")


if __name__ == "__main__":
    main()
