#!/usr/bin/env python
"""Kircher Fig. 10-style grouped-bar plots restricted to significant variants.

Two sensitivity variants of the per-element/per-track-set grouped bar chart
(same visual style as scripts/plot_kircher_figure10.py, reused directly):

- p < 0.05 (raw, unadjusted per-variant p-value from the Kircher deposit)
- FDR < 0.05 (Benjamini-Hochberg correction of that p-value, computed within
  each element separately -- each element is its own saturation-mutagenesis
  screen/hypothesis family, so correcting across elements would be wrong)

Per kircher_experimental_qc_review.md, the Kircher paper itself uses p<1e-5
(NOT FDR-corrected) as its own "significant effect" threshold, and explicitly
only for sensitivity/classification analyses, never as the primary benchmark
filter -- these two plots are exactly that kind of sensitivity check, not a
replacement for the primary (unfiltered, Tags>=10) single-variant benchmark.
No FDR is provided by the paper; the FDR column here is computed by this
script, not sourced from Kircher.

Includes NT/Evo2 alongside Enformer/Borzoi/AlphaGenome (sequence-only, single
"sequence-only" bar each, no track_set) -- see 12_kircher_single_variant.py's
docstring for how their predictions are sourced and joined.

Writes to single_variant/kircher/significant/, the same folder
16_kircher_significant_only.py uses -- these are a different plot family
(per-element/per-track-set grouped bars vs. that script's scatter/heatmap/
decile/direction), consolidated into one folder rather than the previous
separate significant_only/.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from common import OUT, PROJECT, TABLES, corr_stats, ensure_dirs

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "zero_shot/s2f_enformer_borzoi_alphagenome/scripts"))
from plot_kircher_figure10 import plot_grouped  # noqa: E402

PRED_DIR = PROJECT / "kircher_figure10_predictions"
# Ground truth: the curated 14-element table the predictions were built from. Its variant_id
# convention and coordinates match the prediction tables exactly. The raw per-element deposit files
# use different element names (e.g. "PKLR-48h", "TERT-GBM") and, for MSMB, shifted coordinates.
GT_PATH = PROJECT / "kircher_figure10_inputs/figure10_observed_all_variants.tsv"
KIRCHER_DIR = PROJECT / "Kircher"
KIRCHER_OUT = OUT / "single_variant" / "kircher" / "significant"

MODEL_FILES = {
    "enformer": PRED_DIR / "enformer_4kb.variant_scores_by_track_set.tsv.gz",
    "borzoi": PRED_DIR / "borzoi_ens4_papermap_combined.variant_scores_by_track_set.tsv.gz",
    "alphagenome": PRED_DIR / "alphagenome_pt_16kb_papermap_require_all.variant_scores_by_track_set.tsv.gz",
}
# (path, join key column, score column, status column) -- sequence-only, no track_set.
SEQ_MODEL_FILES = {
    "nt": (KIRCHER_DIR / "kircher_nt_unique_variant_predictions.tsv", "variant_hg38", "nt_score", "scoring_status"),
    "evo2": (KIRCHER_DIR / "kircher_evo2_unique_variant_predictions.tsv", "variant_key", "evo2_delta_score", "score_status"),
}
MODEL_LABEL_ARGS = {"alphagenome_label": "AlphaGenome 16kb", "borzoi_label": "Borzoi ens4"}
MODEL_LABEL_MAP = {"enformer": "Enformer", "alphagenome": "AlphaGenome 16kb", "borzoi": "Borzoi ens4", "nt": "NT", "evo2": "Evo2"}


def bh_fdr(pvals: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values."""
    p = pvals.to_numpy(dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return pd.Series(out, index=pvals.index)


def load_all_models_with_significance() -> pd.DataFrame:
    gt_full = pd.read_csv(
        GT_PATH,
        sep="\t",
        usecols=["chrom", "pos", "ref", "alt", "element", "element_type", "variant_id", "observed_log2_effect", "observed_p_value"],
    ).dropna(subset=["variant_id"])
    gt_full = gt_full.rename(columns={"observed_p_value": "p_value"}).drop_duplicates("variant_id")
    gt_full["variant_key"] = (
        gt_full["chrom"] + ":" + gt_full["pos"].astype(str) + ":" + gt_full["ref"].astype(str) + ":" + gt_full["alt"].astype(str)
    )
    gt_full["fdr"] = gt_full.groupby(gt_full["variant_id"].str.split("|").str[0])["p_value"].transform(bh_fdr)
    gt_pval = gt_full[["variant_id", "p_value", "fdr"]]

    frames = []
    for model, path in MODEL_FILES.items():
        df = pd.read_csv(path, sep="\t")
        df["model"] = model
        df = df.merge(gt_pval, on="variant_id", how="left")
        frames.append(df)

    for model, (path, key_col, score_col, status_col) in SEQ_MODEL_FILES.items():
        seq = pd.read_csv(path, sep="\t", usecols=[key_col, score_col, status_col])
        seq = seq.rename(columns={key_col: "variant_key", score_col: "predicted_effect"})
        seq = seq[seq[status_col] == "ok"]
        df = gt_full.merge(seq[["variant_key", "predicted_effect"]], on="variant_key", how="inner")
        df["model"] = model
        df["track_set"] = "sequence-only"
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def spearman_by_element(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, element, track_set), sub in df.groupby(["model", "element", "track_set"]):
        z = sub[["observed_log2_effect", "predicted_effect"]].dropna()
        st = corr_stats(z["observed_log2_effect"], z["predicted_effect"])
        rows.append(
            {
                "model": model,
                "element": element,
                "track_set": track_set,
                "spearman_r": st["spearman_rho"],
                "n_variants": st["n"],
            }
        )
    out = pd.DataFrame(rows)
    out["model_label"] = out["model"].map(MODEL_LABEL_MAP)
    return out


def main() -> None:
    ensure_dirs()
    all_df = load_all_models_with_significance()

    for tag, note, mask_fn in [
        (
            "p_lt_0.05",
            "Restricted to variants with raw p-value < 0.05 (unadjusted; sensitivity check, not the primary benchmark). "
            "Scores use SNVs only. Enformer/Borzoi use 4 kb centered windows; AlphaGenome uses 16 kb input context.",
            lambda d: d["p_value"] < 0.05,
        ),
        (
            "fdr_lt_0.05",
            "Restricted to variants with Benjamini-Hochberg FDR < 0.05, computed within each element separately "
            "(FDR is not provided by Kircher et al.; computed by this script). Sensitivity check, not the primary benchmark.",
            lambda d: d["fdr"] < 0.05,
        ),
    ]:
        sig = all_df[mask_fn(all_df)]
        summary = spearman_by_element(sig)
        summary.to_csv(TABLES / f"kircher_significant_{tag}_by_element.tsv", sep="\t", index=False)
        plot_grouped(summary, KIRCHER_OUT, f"significant_{tag}", MODEL_LABEL_ARGS["borzoi_label"], note, abs_values=True)
        print(f"{tag}: {len(sig):,} / {len(all_df):,} rows kept; wrote {KIRCHER_OUT / f'kircher_figure10_significant_{tag}_4kb_grouped.png'}")


if __name__ == "__main__":
    main()
