#!/usr/bin/env python
"""Add linear-probing (T1) bars to the zero-shot fixed-track-set significant-variant plot.

Reuses the already-computed zero-shot table
`tables/single_variant_fixed_tracksets_significant_correlations.tsv` (built by
script 17_fixed_tracksets_significant_only.py) and appends one "linear
probing" bar per model, sourced from the linear-probe results' precomputed
significant-only table `$PROBE_RESULTS/csv/task1_significant_only_ALL_MODELS.csv`
(same significance definitions as script 17: Siraj emVar==1, Abell
padj_expr<=0.05 & padj_allele<=0.05). The Kircher bar is recomputed below with
per-element BH FDR<0.05, the zero-shot definition.

AlphaGenome/Enformer/Borzoi each probe one fixed layer. NT and Evo2 have no
designated primary layer (reported as a 6-layer sweep); for each of them this
script picks the single best layer per dataset by macro-average Spearman
(same "best of 6 layers" convention the source README's own headline tables
use) and plots that layer's per-cell-type numbers.

Two caveats carried over into the figure footnote:
- Linear-probing predictions are not split by SNV-only vs. all-variant-types
  (unlike the zero-shot track-set scores here) -- the same value is shown in
  both the snv_only and all_available plots, matching the existing Kircher
  convention in script 17.
- The linear-probing "pooled"/Kircher bars are each model's unweighted
  average of its own per-cell-type Spearman (`macro_average_unweighted`),
  not the zero-shot bars' true pooled-row correlation -- these are not the
  same aggregation and should be read as approximately, not exactly,
  comparable.

Common variant set (zero-shot only, not linear probing)
--------------------------------------------------------
Script 17 was changed (see its own module docstring) to restrict every
model's zero-shot bar, within each group, to the intersection of
significant variants every one of the 5 models actually has a score for --
N used to differ by up to ~30% across models in the same group (e.g. Abell
GM12878: NT 882 vs. AlphaGenome 1187 before that fix). This script's top
(zero-shot) panel picks that up automatically since it just re-plots
script 17's already-fixed table; no change needed here for that panel.

The bottom (linear-probing) panel was checked for the same issue and found
NOT to need it: `task1_significant_only_ALL_MODELS.csv`'s own `n_test`
column (per_cell_type scope) differs across models by at most ~1% within
any (dataset, cell_type) group (e.g. Abell GM12878: 2298-2309; Siraj HepG2:
14915-15056) -- nowhere near the zero-shot panel's pre-fix ~30% spread.
Recomputing a matched intersection here is also not feasible from this CSV
alone: it only has aggregate per-cell-type/macro-average metrics (n_test,
spearman, ...), not the underlying per-variant predictions needed to
recompute Spearman over a common variant subset -- that would require
reaching into the raw per-fold probe prediction
files, well beyond this script's existing scope (it deliberately avoids the
heavy per-variant joins entirely, unlike script 17). Given the small,
roughly-uniform-across-models gap and the infeasibility of a low-effort fix,
the linear-probing bars are left as-is.

Kircher linear-probing bar, made comparable to the zero-shot bar
----------------------------------------------------------------
The CSV's Kircher row (cell_type "ALL") is a single Spearman *pooled* over all
14 elements at raw p<0.05 (n_test 8,041) -- mixing 14 unrelated loci's effect
scales, and using a different filter than the zero-shot Kircher bar (mean of
per-element |Spearman R| at per-element BH FDR<0.05, script 13's table).
`kircher_per_element_rows()` now recomputes the Kircher probing bar from the
saved out-of-fold per-variant predictions
(`<model>/predictions/single_variant/kircher/probe_predictions_*.tsv.gz`)
with exactly the zero-shot definition: per-element BH FDR<0.05 on Kircher's
p-value, Spearman within each element, unweighted mean of |R| over the
elements. NT/Evo2 best layer is chosen by this same metric.
Label join trap: `kircher_single_labels.tsv.gz` has several rows per
variant_id for PKLR/TERT/SORT1/LDLR (one per source condition, e.g.
PKLR-24h/48h, TERT-GBM/HEK...). Rows are matched on variant_id AND
experimental_effect == y_true, which selects PKLR-48h/TERT-GBM -- the same
conditions the zero-shot analysis uses. FDR is computed per
element_file_stem so each condition is its own hypothesis family.
Kircher CV holds out whole elements (each element is one locus group, and the 14 groups are assigned to
5 folds), so this bar measures generalization to unseen loci.
Same elements in both panels: some zero-shot track sets don't cover every
element (AlphaGenome DNase-based sets: 10/14; two Borzoi sets: 13/14), so
`kircher_common_elements()` takes the intersection over every plotted
zero-shot series, and both the zero-shot Kircher bars
(`kircher_zero_shot_rows()`, recomputed from script 13's per-element table,
replacing script 17's all-available-elements means) and the probing bars
average over exactly that element set.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import false_discovery_control, spearmanr

from common import COLORS, OUT, SHARE, TABLES, ensure_dirs, normalize_cell_type_column
from common_sets import load_sv_set

LP_CSV = Path(
    os.environ.get("PROBE_RESULTS", os.path.join(os.environ.get("PROJECT_ROOT", "."), "probe_results"))
    + "/csv/task1_significant_only_ALL_MODELS.csv"
)
LP_PRED_DIR = Path(
    os.environ.get("PROBE_RESULTS", os.path.join(os.environ.get("PROJECT_ROOT", "."), "probe_results"))
)
KIRCHER_LABELS = Path(
    str(Path(__file__).resolve().parents[2] / "linear_probing/labels/kircher_single_labels.tsv.gz")
)
KIRCHER_FDR = 0.05
# Plot label for the Kircher group in this figure (script 17's KIRCHER_GROUP says
# "pooled", but both bars here are per-element means, not pooled correlations).
KIRCHER_PLOT_GROUP = "Kircher\nper-element mean"

DATASET_LABEL = {"abell": "Abell", "siraj": "Siraj", "kircher": "Kircher"}
MODEL_LABEL = {
    "enformer": "Enformer",
    "borzoi": "Borzoi",
    "alphagenome": "AlphaGenome",
    "nt": "NT",
    "evo2": "Evo2",
}
SINGLE_LAYER_MODELS = {"enformer", "borzoi", "alphagenome"}
SWEPT_LAYER_MODELS = {"nt", "evo2"}

LP_COLORS = {
    # Matched to this figure's own zero-shot palette (script 17's SERIES), not the
    # global COLORS in common.py, so the two panels read as one consistent model
    # color-family (Enformer=green, AlphaGenome=purple, Borzoi=blue) within this figure.
    "enformer": "#0b7d3b",
    "alphagenome": "#a855f7",
    "borzoi": "#3d7dc1",
    "nt": COLORS["nt"],
    "evo2": "#767676",
}

LP_SERIES = [
    ("enformer", "linear_probing", "Enformer: linear probing", LP_COLORS["enformer"], ""),
    ("borzoi", "linear_probing", "Borzoi: linear probing", LP_COLORS["borzoi"], ""),
    ("alphagenome", "linear_probing", "AlphaGenome: linear probing", LP_COLORS["alphagenome"], ""),
    ("nt", "linear_probing", "NT-v2-500m: linear probing (best layer)", LP_COLORS["nt"], ""),
    ("evo2", "linear_probing", "Evo2-7b: linear probing (best layer)", LP_COLORS["evo2"], ""),
]


def best_layer_per_dataset(df: pd.DataFrame, model: str) -> dict:
    macro = df[(df["model"] == model) & (df["scope"] == "macro_average_unweighted")]
    best = macro.loc[macro.groupby("dataset")["spearman"].idxmax()]
    return dict(zip(best["dataset"], best["layer"]))


def kircher_common_elements(zero_shot_series: list, fdr_table: Path) -> list[str]:
    """Elements with a zero-shot per-element score for every plotted (model, track set)."""
    df = pd.read_csv(fdr_table, sep="\t")
    per_series = [set(df.loc[(df["model"] == m) & (df["track_set"] == t), "element"]) for m, t, *_ in zero_shot_series]
    return sorted(set.intersection(*per_series))


def kircher_zero_shot_rows(zero_shot_series: list, fdr_table: Path, elements: list[str]) -> pd.DataFrame:
    """Zero-shot Kircher bars: mean per-element |Spearman R| over `elements` only."""
    df = pd.read_csv(fdr_table, sep="\t")
    df = df[df["element"].isin(elements)]
    rows = []
    for model, track, *_ in zero_shot_series:
        sub = df[(df["model"] == model) & (df["track_set"] == track)]
        for snv_only in [True, False]:
            rows.append({
                "dataset": "kircher",
                "cell_type": "mean across elements",
                "snv_only": snv_only,
                "model_norm": model,
                "track_set": track,
                "model_label": MODEL_LABEL[model],
                "n_elements": sub["element"].nunique(),
                "spearman_r": sub["spearman_r"].abs().mean(),
                "group": KIRCHER_PLOT_GROUP,
            })
    return pd.DataFrame(rows)


def kircher_per_element_rows(elements: list[str]) -> pd.DataFrame:
    """Kircher probing bar with the zero-shot definition: mean per-element |Spearman R|, per-element FDR<0.05."""
    labels = pd.read_csv(KIRCHER_LABELS, sep="\t")
    labels["fdr"] = np.nan
    for _, g in labels.groupby("element_file_stem"):
        ok = g["p_value"].notna()
        labels.loc[g.index[ok], "fdr"] = false_discovery_control(g.loc[ok, "p_value"].to_numpy())
    labels = labels[["variant_id", "element", "experimental_effect", "fdr"]]

    rows = []
    for model in SINGLE_LAYER_MODELS | SWEPT_LAYER_MODELS:
        best = None
        for f in sorted((LP_PRED_DIR / model / "predictions" / "single_variant" / "kircher").glob("probe_predictions_*.tsv.gz")):
            pred = pd.read_csv(f, sep="\t").merge(labels, on="variant_id")
            # Pick the label row (source condition) whose effect this probe was actually trained/tested on.
            pred = pred[np.isclose(pred["y_true"], pred["experimental_effect"])].drop_duplicates("variant_id")
            sig = pred[(pred["fdr"] < KIRCHER_FDR) & pred["element"].isin(elements)]
            per_element = sig.groupby("element").apply(
                lambda g: spearmanr(g["y_true"], g["y_pred"])[0], include_groups=False
            )
            score = float(per_element.abs().mean())
            if best is None or score > best["spearman_r"]:
                best = {
                    "group": KIRCHER_PLOT_GROUP,
                    "model_norm": model,
                    "spearman_r": score,
                    "n_elements": int(per_element.notna().sum()),
                    "n_variants": len(sig),
                    "layer": f.name.split("_kircher_")[-1].removesuffix(".tsv.gz"),
                }
        rows.append(best)
    return pd.DataFrame(rows)


def linear_probing_rows(kircher_elements: list[str]) -> pd.DataFrame:
    """Abell/Siraj probing bars computed on the canonical common set
    (significant units only, tables/common_sets/) from each model's per-variant
    out-of-fold predictions, against the same experimental effect used for the
    zero-shot panel. NT/Evo2 use the best layer per dataset (macro Spearman,
    from the package summary CSV). Siraj "pooled" is the pooled correlation
    over all cell types, matching the zero-shot panel's definition."""
    csv = pd.read_csv(LP_CSV)
    rows = []
    for dataset in ["abell", "siraj"]:
        truth = load_sv_set(dataset, sig_only=True)[["variant_key", "cell_type", "experimental_effect"]]
        for model in SINGLE_LAYER_MODELS | SWEPT_LAYER_MODELS:
            pred = pd.read_csv(
                SHARE / "single_variant" / "linear_probing" / dataset / model / "prediction_unique.tsv.gz",
                sep="\t", usecols=["layer", "variant_id", "cell_type", "y_pred"],
            )
            if model in SWEPT_LAYER_MODELS:
                pred = pred[pred["layer"] == best_layer_per_dataset(csv, model)[dataset]]
            pred = normalize_cell_type_column(pred).rename(columns={"variant_id": "variant_key"})
            if dataset == "abell":  # single cell type; NT/Evo2 files label it "ALL"
                pred["cell_type"] = "GM12878"
            m = truth.merge(pred[["variant_key", "cell_type", "y_pred"]].dropna(), on=["variant_key", "cell_type"], how="left")
            if m["y_pred"].isna().any():
                raise ValueError(f"{dataset}/{model}: {int(m['y_pred'].isna().sum())} set units lack a probe prediction")
            groups = [(ct, m[m["cell_type"] == ct]) for ct in sorted(m["cell_type"].unique())]
            if dataset == "siraj":
                groups.append(("pooled", m))
            for ct, g in groups:
                group = f"{DATASET_LABEL[dataset]}\n{ct}"
                rows.append({
                    "group": group, "model_norm": model, "n_variants": len(g),
                    "spearman_r": abs(spearmanr(g["experimental_effect"], g["y_pred"])[0]),
                })

    out = pd.concat(
        [pd.DataFrame(rows).drop_duplicates(subset=["group", "model_norm"]), kircher_per_element_rows(kircher_elements)],
        ignore_index=True,
    )
    out["track_set"] = "linear_probing"
    out["model_label"] = out["model_norm"].map(MODEL_LABEL)
    # Same value shown for both snv_only settings, matching script 17's Kircher convention.
    return pd.concat(
        [out.assign(snv_only=True), out.assign(snv_only=False)],
        ignore_index=True,
    )


def _draw_bars(ax, series: list, df: pd.DataFrame, groups: list[str]) -> None:
    x = list(range(len(groups)))
    n_series = len(series)
    width = 0.82 / n_series
    offsets = [(i - (n_series - 1) / 2) * width for i in range(n_series)]

    for i, (model, track, label, color, hatch) in enumerate(series):
        vals = []
        for group in groups:
            hit = df[(df["group"] == group) & (df["model_norm"] == model) & (df["track_set"] == track)]
            vals.append(float(hit["spearman_r"].iloc[0]) if len(hit) else None)
        label_written = False
        for xpos, val in zip(x, vals):
            if val is None or pd.isna(val):
                continue
            ax.bar(
                xpos + offsets[i],
                val,
                width=width * 0.96,
                label=label if not label_written else None,
                color=color,
                edgecolor="black",
                linewidth=0.35,
                hatch=hatch,
            )
            label_written = True

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=13)
    ax.set_ylabel("|Spearman R|", fontsize=14)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def plot_two_panel(
    zero_shot_series: list,
    lp_series: list,
    df: pd.DataFrame,
    groups: list[str],
    outfile: Path,
) -> None:
    """Top panel: zero-shot fixed-track-set bars. Bottom panel: linear-probing bars. Shared y-axis."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(max(12.0, 1.85 * len(groups)), 10.0), sharex=True, sharey=True,
        gridspec_kw={"hspace": 0.15},
    )

    zero_df = df[df["track_set"] != "linear_probing"]
    lp_df = df[df["track_set"] == "linear_probing"]

    _draw_bars(ax1, zero_shot_series, zero_df, groups)
    _draw_bars(ax2, lp_series, lp_df, groups)
    plt.setp(ax1.get_xticklabels(), visible=False)
    ax1.set_xlabel("")

    ax1.set_title("Single-variant zero-shot benchmark", fontsize=17, loc="center")
    ax2.set_title("Single-variant linear-probing benchmark", fontsize=17, loc="center")

    ymax = df["spearman_r"].max(skipna=True)
    ymin = df["spearman_r"].min(skipna=True)
    ax1.set_ylim(min(-0.05, ymin * 1.28), max(0.05, ymax * 1.35))

    # Pad to a multiple of ncol so matplotlib's column-major legend fill keeps each
    # model's track-set entries together in one column instead of spilling the last
    # one (Borzoi: DNase+H3K+RNA) into the next column.
    handles1, labels1 = ax1.get_legend_handles_labels()
    pad1 = (-len(handles1)) % 4
    handles1 += [Patch(alpha=0, linewidth=0)] * pad1
    labels1 += [""] * pad1
    ax1.legend(handles1, labels1, loc="upper center", ncol=4, frameon=True, framealpha=0.85, edgecolor="none", fontsize=9.5)
    ax2.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.85, edgecolor="none", fontsize=9.5)

    fig.tight_layout(pad=0.6)
    fig.savefig(outfile.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(outfile.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    from importlib import import_module

    base_mod = import_module("17_fixed_tracksets_significant_only")

    zero_shot = pd.read_csv(TABLES / "single_variant_fixed_tracksets_significant_correlations.tsv", sep="\t")
    # Kircher: both panels restricted to the elements every zero-shot series covers.
    kircher_elements = kircher_common_elements(base_mod.SERIES, base_mod.KIRCHER_FDR_TABLE)
    print(f"Kircher common elements ({len(kircher_elements)}): {', '.join(kircher_elements)}")
    zero_shot = pd.concat(
        [
            zero_shot[zero_shot["dataset"] != "kircher"],
            kircher_zero_shot_rows(base_mod.SERIES, base_mod.KIRCHER_FDR_TABLE, kircher_elements),
        ],
        ignore_index=True,
    )
    lp = linear_probing_rows(kircher_elements)
    combined = pd.concat([zero_shot, lp], ignore_index=True)
    combined.to_csv(TABLES / "single_variant_fixed_tracksets_significant_with_linear_probing.tsv", sep="\t", index=False)

    groups = [
        "Abell\nGM12878",
        "Siraj\nA549",
        "Siraj\nHCT116",
        "Siraj\nHepG2",
        "Siraj\nK562",
        "Siraj\nSK-N-SH",
        "Siraj\npooled",
        KIRCHER_PLOT_GROUP,
    ]

    for snv_only, outfile in [
        (True, OUT / "single_variant" / "cross_dataset" / "single_variant_snv_only_fixed_tracksets_significant_with_linear_probing"),
        (False, OUT / "single_variant" / "cross_dataset" / "single_variant_all_available_fixed_tracksets_significant_with_linear_probing"),
    ]:
        sub = combined[combined["snv_only"] == snv_only].copy()
        plot_two_panel(base_mod.SERIES, LP_SERIES, sub, groups, outfile)

    print("Wrote linear-probing-augmented significant-variant plots to "
          f"{OUT / 'single_variant' / 'cross_dataset'}")


if __name__ == "__main__":
    main()
