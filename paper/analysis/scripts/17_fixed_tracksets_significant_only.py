#!/usr/bin/env python
"""Figure 3 (zero-shot part): single-variant benchmark on each dataset's significant variants, by fixed track set.

Significance follows each study's definition:
- Siraj: emVar (active element and allelic FDR < 0.1), per cell type;
- Abell: padj_expr <= 0.05 and padj_allele <= 0.05 (Abell's allelic-hit definition);
- Kircher: per-element BH FDR < 0.05.

Spearman/Pearson are recomputed from the per-variant, per-track-set score tables under $PROJECT_ROOT
(share/<dataset>_full_single_variant_minimal_share/data/..._variant_scores_by_track_set.tsv.gz). The
Siraj table (18.2M rows) is read in chunks and filtered to significant rows per chunk; run this script as
a batch job. NT and Evo 2 are joined from the zero-shot prediction tables
(`load_sequence_only_predictions_corrected`). The Abell NT predictions include 202 significant SNVs scored
in a separate run (`load_nt_abell_predictions_patched`).

Within every bar group, each model is evaluated on the intersection of significant variants that all five
models score (`common_keys_for_group` / `restrict_to_common`), so bars in a group share the same variants.

Kircher enters as one pooled bar group: the mean of the per-element |Spearman| at FDR < 0.05, read from
`tables/kircher_significant_fdr_lt_0.05_by_element.tsv` (written by 13_kircher_significant_only.py). Kircher
elements are different loci, so a single pooled Spearman would mix incomparable scales.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common_sets import load_sv_set, sv_keys
from common import (
    OUT,
    SHARE,
    TABLES,
    add_variant_key,
    corr_stats,
    ensure_dirs,
    load_single_ground_truth,
    read_table,
)

PROJECT = Path(os.environ.get("PROJECT_ROOT", "."))
ABELL_TRACKS = PROJECT / "share/abell_full_single_variant_minimal_share/data/abell_full_single_variant_variant_scores_by_track_set.tsv.gz"
SIRAJ_TRACKS = PROJECT / "share/siraj_full_single_variant_minimal_share/data/siraj_full_single_variant_variant_scores_by_track_set.tsv.gz"
KIRCHER_FDR_TABLE = TABLES / "kircher_significant_fdr_lt_0.05_by_element.tsv"
KIRCHER_GROUP = "Kircher\npooled"

# The 202 significant Abell SNVs NT should have been able to score all along
# (its own raw prediction file just had older/smaller coverage than the other
# models) -- scored in a separate run, verified bit-for-bit
# against nt_predictions.tsv's own diagnostic columns. See module docstring.
NT_ABELL_EXTRA_PATH = PROJECT / "NT/Abell/Single_Variant_Predictions/nt_predictions_missing_snvs_new.tsv"

DATASET_LABEL = {"abell": "Abell", "siraj": "Siraj", "kircher": "Kircher"}

SV_PLOTDIR = OUT / "single_variant" / "cross_dataset"

SERIES = [
    ("enformer", "DNase", "Enformer: DNase", "#9ad08f", ""),
    ("enformer", "DNase+H3K", "Enformer: DNase+H3K", "#38a854", ""),
    ("enformer", "CAGE", "Enformer: CAGE", "#0b7d3b", ""),
    ("enformer", "DNase+H3K+CAGE", "Enformer: DNase+H3K+CAGE", "#075c37", ""),
    ("alphagenome", "DNase", "AlphaGenome 16kb: DNase", "#d8b4fe", ""),
    ("alphagenome", "DNase+H3K", "AlphaGenome 16kb: DNase+H3K", "#a855f7", ""),
    ("alphagenome", "CAGE", "AlphaGenome 16kb: CAGE", "#7e22ce", ""),
    ("alphagenome", "DNase+H3K+CAGE", "AlphaGenome 16kb: DNase+H3K+CAGE", "#581c87", ""),
    ("borzoi", "DNase", "Borzoi: DNase", "#87ceeb", "//"),
    ("borzoi", "DNase+H3K", "Borzoi: DNase+H3K", "#6aa4d9", "//"),
    ("borzoi", "RNA", "Borzoi: RNA", "#3b6fa0", ""),
    ("borzoi", "DNase+H3K+RNA", "Borzoi: DNase+H3K+RNA", "#1c3f66", ""),
    ("nt", "sequence-only", "NT-v2-500m: sequence-only", "#f58518", ""),
    ("evo2", "sequence-only", "Evo2-7b: sequence-only", "#767676", ""),
]
WANTED_TRACKS = {f"{m}|{t}" for m, t, _, _, _ in SERIES}

MODEL_LABEL = {
    "enformer": "Enformer",
    "borzoi": "Borzoi",
    "alphagenome": "AlphaGenome 16kb",
    "nt": "NT",
    "evo2": "Evo2",
}
ALL_MODELS = {"enformer", "borzoi", "alphagenome", "nt", "evo2"}


def parse_variant_id(s: pd.Series) -> pd.DataFrame:
    """variant_id format: '{dataset}|{cell_type}|{chrom}:{pos}:{ref}>{alt}'."""
    parts = s.str.split("|", n=2, expand=True)
    rest = parts[2].str.extract(r"^(?P<chrom>[^:]+):(?P<pos>\d+):(?P<ref>[^>]+)>(?P<alt>.+)$")
    variant_key = rest["chrom"] + ":" + rest["pos"] + ":" + rest["ref"] + ":" + rest["alt"]
    return pd.DataFrame({"cell_type": parts[1].to_numpy(), "variant_key": variant_key.to_numpy()})


def abell_wide_s4_hit_variants() -> pd.DataFrame:
    """The 1,257 allelic hits (any pool significant), matching
    24_abell_style_variant_prioritization.py's ground truth exactly --
    replaces the previous long-table/common.py hit definition (1,190
    hits), which used a different aggregation (mean padj across pools,
    then threshold) and was already flagged as inconsistent with the rest
    of the project's Abell hit-calling."""
    s4 = pd.read_csv(
        PROJECT / "share/abell_mpra_hg38_full/abell_supp_table_s4_single_variant_effects.hg38.full.wide.tsv.gz",
        sep="\t",
    )
    s4["variant_key"] = s4["hg38_chrom"] + ":" + s4["hg38_pos"].astype(str) + ":" + s4["hg38_ref"] + ":" + s4["hg38_alt"]
    s4["hit"] = (s4["padj_allele"] < 0.05) & (s4["padj_expr"] < 0.05)
    hits = s4.groupby("variant_key")["hit"].any()
    out = hits[hits].reset_index()[["variant_key"]]
    out["cell_type"] = "GM12878"
    return out


def significance_lookup(dataset: str) -> pd.DataFrame:
    """Significant units of the canonical common set (tables/common_sets/,
    built by 00_build_common_sets.py): Abell allelic hits / Siraj emVars that
    all 5 models score in both readouts."""
    return load_sv_set(dataset, sig_only=True)[["variant_key", "cell_type"]].drop_duplicates()


def track_based_significant(dataset: str, path: Path, chunked: bool) -> pd.DataFrame:
    sig_keys = significance_lookup(dataset)
    sig_keys["is_sig"] = True

    keep_frames = []
    reader = pd.read_csv(
        path,
        sep="\t",
        usecols=["variant_id", "is_snv", "model", "track_set", "predicted_effect"],
        chunksize=2_000_000 if chunked else None,
    )
    chunks = reader if chunked else [reader]
    for chunk in chunks:
        chunk = chunk[(chunk["model"] + "|" + chunk["track_set"]).isin(WANTED_TRACKS)]
        if not len(chunk):
            continue
        parsed = parse_variant_id(chunk["variant_id"])
        chunk = pd.concat([chunk.reset_index(drop=True), parsed.reset_index(drop=True)], axis=1)
        merged = chunk.merge(sig_keys, on=["variant_key", "cell_type"], how="inner")
        if len(merged):
            keep_frames.append(merged)
    if not keep_frames:
        return pd.DataFrame(columns=["cell_type", "model", "track_set", "is_snv", "predicted_effect", "variant_key"])
    return pd.concat(keep_frames, ignore_index=True)


def load_sequence_only_predictions_corrected(dataset: str, model: str) -> pd.DataFrame:
    """NT/Evo 2 single-variant zero-shot predictions from the zero_shot/ prediction tables."""
    path = SHARE / "single_variant" / "zero_shot" / dataset / model / f"{model}_{dataset}_standardized_single_variant_predictions.tsv.gz"
    df = read_table(path)
    df = add_variant_key(df)
    return df[["variant_key", "prediction"]].drop_duplicates("variant_key")


def load_nt_abell_predictions_patched() -> pd.DataFrame:
    """NT's standard 24,120 Abell predictions, plus the 202 previously-missing
    significant SNVs NT should have been able to score all along (see module
    docstring). Columns: variant_key, prediction (nt_score for the new rows,
    same convention as the original file's `prediction` column)."""
    base = load_sequence_only_predictions_corrected("abell", "nt")
    extra = pd.read_csv(NT_ABELL_EXTRA_PATH, sep="\t")
    extra = extra[extra["scoring_status"] == "ok"].copy()
    if len(extra) != 202:
        raise ValueError(f"Expected 202 'ok' rows in {NT_ABELL_EXTRA_PATH}, found {len(extra)}")
    extra = add_variant_key(extra, chrom="hg38_chrom", pos="hg38_pos", ref="hg38_ref", alt="hg38_alt")
    extra = extra.rename(columns={"nt_score": "prediction"})[["variant_key", "prediction"]]
    overlap = set(base["variant_key"]) & set(extra["variant_key"])
    if overlap:
        raise ValueError(
            f"Unexpected overlap between NT's existing Abell predictions and the 202 "
            f"'missing SNV' rows: {len(overlap)} variant_key(s) ({sorted(overlap)[:5]}...)"
        )
    return pd.concat([base, extra], ignore_index=True).drop_duplicates("variant_key")


def sequence_only_significant_rows(dataset: str, model: str) -> pd.DataFrame:
    """Significant, ground-truth-joined rows for a sequence-only model (NT/
    Evo2), at the same row granularity as `track_based_significant()`'s output
    (model, track_set='sequence-only', variant_key, cell_type, is_snv,
    predicted_effect), so both can feed the same common-variant-set logic."""
    gt = load_single_ground_truth(dataset)
    if dataset == "abell" and model == "nt":
        pred = load_nt_abell_predictions_patched()
    else:
        pred = load_sequence_only_predictions_corrected(dataset, model)
    merged = gt.merge(pred, on="variant_key", how="left")
    sig_keys = significance_lookup(dataset)
    if dataset == "siraj":
        sig = merged.merge(sig_keys, on=["variant_key", "cell_type"], how="inner")
    else:
        sig = merged[merged["variant_key"].isin(sig_keys["variant_key"])].copy()
    parts = sig["variant_key"].astype(str).str.split(":", expand=True)
    sig["is_snv"] = parts[2].str.len().eq(1) & parts[3].str.len().eq(1) if parts.shape[1] >= 4 else False
    sig["model"] = model
    sig["track_set"] = "sequence-only"
    sig = sig.rename(columns={"prediction": "predicted_effect"})
    return sig[["model", "track_set", "variant_key", "cell_type", "is_snv", "predicted_effect"]]


def build_significant_long(dataset: str, path: Path, chunked: bool) -> pd.DataFrame:
    """One row per (model, track_set, variant_key, cell_type) among this
    dataset's significant variants, covering all 5 models: enformer/borzoi/
    alphagenome via the per-track-set score table (track-based, possibly
    multiple track_set bars per model), nt/evo2 via their single
    sequence-only score (track_set='sequence-only'). `predicted_effect` may
    be null for a given (model, track_set, variant, cell_type) row -- that is
    resolved (dropped) by `common_keys_for_group`/final aggregation, not here.
    """
    track_rows = track_based_significant(dataset, path, chunked=chunked)
    seq_frames = [sequence_only_significant_rows(dataset, model) for model in ["nt", "evo2"]]
    cols = ["model", "track_set", "variant_key", "cell_type", "is_snv", "predicted_effect"]
    return pd.concat([track_rows[cols]] + [f[cols] for f in seq_frames], ignore_index=True)


def common_keys_for_group(long_df: pd.DataFrame, cell_types) -> set:
    """The set of (variant_key, cell_type) pairs where EVERY one of the 5
    models has at least one valid (non-null predicted_effect) score in ANY of
    its own track_sets, restricted to `cell_types` (None = pooled, i.e. all
    cell types in `long_df`). Mirrors `22_combined_pairwise_scatter.py`'s
    `restrict_to_common()`/`common_keys()` pattern for the pairwise figure.
    A model's variant availability does not depend on which track_set bar is
    being drawn (track_set only selects which assay tracks are summed; a
    track_set combo can be *structurally* absent for a cell type -- e.g. no
    standalone "CAGE" bar where that cell type has no CAGE track -- but that
    shows up as the row being entirely absent, not as a null score, so
    computing availability per-model rather than per-(model, track_set) is
    correct and does not force in track/cell-type combinations that never
    existed)."""
    sub = long_df if cell_types is None else long_df[long_df["cell_type"].isin(cell_types)]
    sub = sub.dropna(subset=["predicted_effect"])
    per_model_keys = {model: set(zip(g["variant_key"], g["cell_type"])) for model, g in sub.groupby("model")}
    missing = ALL_MODELS - set(per_model_keys)
    if missing:
        raise ValueError(f"No valid significant scores at all for model(s) {missing} in this group")
    return set.intersection(*per_model_keys.values())


def set_keys_for_group(dataset: str, cell_types) -> set:
    keys = sv_keys(dataset, sig_only=True)
    return keys if cell_types is None else {k for k in keys if k[1] in cell_types}


def restrict_to_common(long_df: pd.DataFrame, common: set) -> pd.DataFrame:
    keys = list(zip(long_df["variant_key"], long_df["cell_type"]))
    mask = [k in common for k in keys]
    return long_df[mask]


def summarize_common(dataset: str, long_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate `long_df` (all 5 models' significant rows for this dataset)
    into one row per (group, snv_only, model, track_set), restricting every
    model to the common significant-variant intersection for that group
    (computed once per group across the full variant population, i.e. before
    the snv_only split -- so the snv_only=True slice is simply the
    intersection-restricted rows further filtered by is_snv, staying
    consistent with the all_available slice rather than using a
    separately-computed intersection)."""
    gt_small = load_sv_set(dataset, sig_only=True)[["variant_key", "cell_type", "experimental_effect"]]
    long_df = long_df.merge(gt_small, on=["variant_key", "cell_type"], how="inner")

    cell_types_present = sorted(long_df["cell_type"].dropna().unique())
    groupings = [(ct, [ct]) for ct in cell_types_present]
    if dataset == "siraj":
        groupings.append(("pooled", None))

    rows = []
    for cell_type_label, cell_types in groupings:
        common = set_keys_for_group(dataset, cell_types)
        missing = common_keys_for_group(long_df, cell_types)
        if missing != common:
            raise ValueError(f"{dataset}/{cell_type_label}: {len(common - missing)} set units lack a score for some model")
        sub_group = long_df if cell_types is None else long_df[long_df["cell_type"].isin(cell_types)]
        sub_common = restrict_to_common(sub_group, common)
        for is_snv, sub_snv in [(False, sub_common), (True, sub_common[sub_common["is_snv"]])]:
            for (model, track_set), sub in sub_snv.groupby(["model", "track_set"]):
                z = sub[["experimental_effect", "predicted_effect"]].dropna()
                st = corr_stats(z["experimental_effect"], z["predicted_effect"])
                rows.append(
                    {
                        "dataset": dataset,
                        "cell_type": cell_type_label,
                        "snv_only": is_snv,
                        "model_norm": model,
                        "track_set": track_set,
                        "model_label": MODEL_LABEL[model],
                        "n_variants": st["n"],
                        "n_common_group": len(common),
                        # Shown as |R| to match kircher_significant_summary() below
                        # and this figure's "|Spearman R|" axis label.
                        "spearman_r": abs(st["spearman_rho"]),
                        "pearson_r": abs(st["pearson_r"]),
                    }
                )
    out = pd.DataFrame(rows)
    # Keep only bars computed on the group's full set: track sets that are
    # structurally absent in some cell types (standalone CAGE in HCT116/
    # SK-N-SH) would otherwise cover fewer variants in the pooled group.
    incomplete = out[~out["snv_only"] & (out["n_variants"] < out["n_common_group"])]
    drop = set(zip(incomplete["cell_type"], incomplete["model_norm"], incomplete["track_set"]))
    out = out[[k not in drop for k in zip(out["cell_type"], out["model_norm"], out["track_set"])]]
    out["group"] = out.apply(lambda r: f"{DATASET_LABEL[dataset]}\n{r['cell_type']}", axis=1)
    return out


def kircher_significant_summary() -> pd.DataFrame:
    df = pd.read_csv(KIRCHER_FDR_TABLE, sep="\t")
    df = df[(df["model"] + "|" + df["track_set"]).isin(WANTED_TRACKS)].copy()
    df["abs_spearman_r"] = df["spearman_r"].abs()
    agg = (
        df.groupby(["model", "track_set"])
        .agg(spearman_r=("abs_spearman_r", "mean"), n_elements=("element", "nunique"))
        .reset_index()
    )
    rows = []
    for _, r in agg.iterrows():
        for snv_only in [True, False]:
            rows.append(
                {
                    "dataset": "kircher",
                    "cell_type": "mean across elements",
                    "snv_only": snv_only,
                    "model_norm": r["model"],
                    "track_set": r["track_set"],
                    "model_label": MODEL_LABEL[r["model"]],
                    "n_variants": pd.NA,
                    "n_elements": int(r["n_elements"]),
                    "spearman_r": r["spearman_r"],
                    "pearson_r": pd.NA,
                }
            )
    out = pd.DataFrame(rows)
    out["group"] = KIRCHER_GROUP
    return out


def plot_grouped(df: pd.DataFrame, groups: list[str], title: str, outfile: Path, footnote: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(max(12.0, 1.85 * len(groups)), 6.0))
    x = list(range(len(groups)))
    n_series = len(SERIES)
    width = 0.82 / n_series
    offsets = [(i - (n_series - 1) / 2) * width for i in range(n_series)]

    for i, (model, track, label, color, hatch) in enumerate(SERIES):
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
    ax.set_xticklabels(groups, fontsize=10)
    ax.set_ylabel("|Spearman R|")
    ax.set_title(title, pad=12)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ymax = df["spearman_r"].max(skipna=True)
    ymin = df["spearman_r"].min(skipna=True)
    top = max(0.05, ymax * 1.28)
    bottom = min(-0.05, ymin * 1.28)
    ax.set_ylim(bottom, top)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.995), frameon=False, fontsize=9)
    if footnote:
        fig.text(0.5, 0.025, footnote, ha="center", va="bottom", fontsize=10, color="#444444")
    fig.tight_layout(rect=(0, 0.06 if footnote else 0.02, 1, 0.82))
    fig.savefig(outfile.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(outfile.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()

    abell_long = build_significant_long("abell", ABELL_TRACKS, chunked=False)
    abell_summary = summarize_common("abell", abell_long)

    siraj_long = build_significant_long("siraj", SIRAJ_TRACKS, chunked=True)
    siraj_summary = summarize_common("siraj", siraj_long)

    kircher_summary = kircher_significant_summary()

    all_summary = pd.concat([abell_summary, siraj_summary, kircher_summary], ignore_index=True)
    all_summary.to_csv(TABLES / "single_variant_fixed_tracksets_significant_correlations.tsv", sep="\t", index=False)

    groups = [
        "Abell\nGM12878",
        "Siraj\nA549",
        "Siraj\nHCT116",
        "Siraj\nHepG2",
        "Siraj\nK562",
        "Siraj\nSK-N-SH",
        "Siraj\npooled",
        KIRCHER_GROUP,
    ]
    plot_grouped(
        all_summary[all_summary["snv_only"] == True],  # noqa: E712
        groups,
        "Single-variant MPRA benchmark: SNVs, significant variants",
        SV_PLOTDIR / "single_variant_snv_only_fixed_tracksets_significant",
    )
    plot_grouped(
        all_summary[all_summary["snv_only"] == False],  # noqa: E712
        groups,
        "Single-variant MPRA benchmark: significant variants, all variant types",
        SV_PLOTDIR / "single_variant_all_available_fixed_tracksets_significant",
    )
    print(f"Wrote significant-only fixed track-set single-variant plots to {SV_PLOTDIR}")


if __name__ == "__main__":
    main()
