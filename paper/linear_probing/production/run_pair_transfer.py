#!/usr/bin/env python3
"""Pair-transfer scoring (Task 2) -- reuses the CANONICAL, unmodified
scripts/run_linear_probe.py::score_haplotypes() and the persisted per-fold single-variant probes.
Never refits the probe or the scaler on pair data (PROBING_PROTOCOL.yaml sec 8: training_rule).

Scoring is locus-held-out (primary_locus_held_out, the protocol's own primary rule): each pair is
scored by the probe whose outer-TRAINING set excluded that pair's own locus fold entirely -- outer
fold == the pair's fold. Neither A nor B, nor anything else at that locus, was ever seen as a
single-variant training example.

Reports TWO populations from that same scoring pass, not two different scoring rules:

  row-level: one row per (pair, cell_type) observation -- Siraj's pair table is genuinely
    (pair x cell_type) row-level (2,504 unique coordinate pairs x up to 5 cell types each = 9,988
    rows), and each cell type gets its own fitted probe, so pooling all rows together lets the
    larger cell types dominate exactly the way PROBING_PROTOCOL.yaml warns against for single-
    variant Siraj scoring ("pooled variant x cell-type rows are never used for the primary
    summary"). Also reports the unweighted macro-average across cell types, the direct pair-
    transfer analog of that same rule (Abell has one cell type, so this is a no-op there).

  unique_pair: collapsed to one row per coordinate pair (the unique-pair population used
    for NT reporting) -- label = flagged non-additive in ANY of its cell types; T3 score = mean (and max)
    of |epsilon_pred| across those cell types; T2 correlation uses the row carrying the official
    mpra_epsilon (defined for only the significant subset, so at most one row per pair). This
    collapse rule is a choice made here: the NT unique-pair report gives n=2,182 for Siraj but does
    not state how multi-cell-type rows were combined.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pair_common as pc  # noqa: E402

# Siraj's pair-level table (a different source file from the single-variant labels) spells two of
# the five cell types differently: HEPG2/SKNSH vs the single-variant side's HepG2/SK-N-SH. A549,
# HCT116, K562 already match as-is. Verified by diffing the persisted probe bank's cell_type keys
# against siraj_pair_level_table.hg38.tsv's own cell_type column -- without this, half of Siraj's
# pairs (the HepG2/SK-N-SH ones) silently found no matching probe and were dropped.
CELL_TYPE_ALIASES = {"HEPG2": "HepG2", "SKNSH": "SK-N-SH"}

sys.path.insert(0, str(HERE.parent / "scripts"))
from run_linear_probe import score_haplotypes  # noqa: E402  (canonical, unmodified)


def load_probe_bank(single_variant_results_dir: Path, dataset: str, model: str) -> dict:
    npz = np.load(single_variant_results_dir / f"probe_coefficients_{dataset}_{model}.npz")
    index = pd.read_csv(single_variant_results_dir / f"probe_coefficient_index_{dataset}_{model}.tsv", sep="\t")
    bank = {}
    for _, r in index.iterrows():
        key = r["key"]
        scaler = StandardScaler()
        scaler.mean_ = npz[f"{key}|scaler_mean"]
        scaler.scale_ = npz[f"{key}|scaler_scale"]
        scaler.n_features_in_ = scaler.mean_.shape[0]
        probe = Ridge()
        probe.coef_ = npz[f"{key}|coef"]
        probe.intercept_ = npz[f"{key}|intercept"][0]
        bank[(str(r["cell_type"]), int(r["outer_fold"]))] = {"scaler": scaler, "probe": probe, "alpha": r["alpha"]}
    return bank


def load_pair_embeddings(model: str, dataset: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    emb_dir = HERE.parent / "embeddings" / model / dataset
    meta = pd.read_csv(emb_dir / "pair_metadata.tsv.gz", sep="\t", low_memory=False,
                       dtype={"haplotype": str})
    arrays = {}
    for code in ("00", "10", "01", "11"):
        sub = meta.loc[meta.haplotype == code].sort_values("embedding_row")
        fname = sub["embedding_file"].iloc[0]
        arrays[code] = np.load(emb_dir / fname)
    return meta, arrays


def score_locus_held_out(bank: dict, arrays: dict, gt: pd.DataFrame, pair_order: list,
                         fold_by_pair: pd.Series, stratify: bool) -> tuple[pd.DataFrame, int]:
    results, missing = [], 0
    for i, pair_id in enumerate(pair_order):
        fold = int(fold_by_pair.loc[pair_id])
        raw_stratum = str(gt.loc[i, "cell_type"]) if stratify else "ALL"
        stratum = CELL_TYPE_ALIASES.get(raw_stratum, raw_stratum)
        key = (stratum, fold)
        if key not in bank:
            missing += 1
            continue
        fit = bank[key]
        scored = score_haplotypes(fit["scaler"], fit["probe"], arrays["00"][i:i + 1], arrays["10"][i:i + 1],
                                   arrays["01"][i:i + 1], arrays["11"][i:i + 1])
        results.append({"pair_id": pair_id, "stratum": stratum, "fold": fold,
                        "epsilon_pred": float(scored["epsilon_pred"][0]),
                        "joint_hat": float(scored["joint_hat_AB"][0]),
                        "additive_hat": float(scored["additive_hat_AB"][0])})
    return pd.DataFrame(results), missing


def detection_metrics(y_true: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    if 0 < y_true.sum() < len(y_true):
        return float(roc_auc_score(y_true, score)), float(average_precision_score(y_true, score))
    return float("nan"), float("nan")


def row_level_metrics(scored_df: pd.DataFrame, gt: pd.DataFrame, nonadd_col: str, epsilon_col: str) -> dict:
    df = scored_df.merge(gt, on="pair_id", how="left")
    metrics = {"n_pairs": len(df), "n_positives": int(df[nonadd_col].sum())}
    metrics["auroc"], metrics["auprc"] = detection_metrics(df[nonadd_col].astype(bool).to_numpy(),
                                                            np.abs(df["epsilon_pred"].to_numpy()))
    has_eps = df[epsilon_col].notna()
    if has_eps.sum() >= 3:
        metrics["spearman"] = float(spearmanr(df.loc[has_eps, epsilon_col], df.loc[has_eps, "epsilon_pred"]).correlation)
        metrics["pearson"] = float(pearsonr(df.loc[has_eps, epsilon_col], df.loc[has_eps, "epsilon_pred"])[0])
        metrics["pearson_additive_baseline"] = float(pearsonr(df.loc[has_eps, epsilon_col], df.loc[has_eps, "additive_hat"])[0])
    else:
        metrics["spearman"] = metrics["pearson"] = metrics["pearson_additive_baseline"] = float("nan")
    metrics["n_pairs_with_official_epsilon"] = int(has_eps.sum())

    # macro-average across cell-type strata -- the pair-transfer analog of the single-variant rule
    # "pooled variant x cell-type rows are never used for the primary summary" (no-op for Abell,
    # which has one stratum).
    per_stratum = []
    for stratum, sub in df.groupby("stratum"):
        a, p = detection_metrics(sub[nonadd_col].astype(bool).to_numpy(), np.abs(sub["epsilon_pred"].to_numpy()))
        per_stratum.append({"stratum": stratum, "n": len(sub), "n_positives": int(sub[nonadd_col].sum()),
                            "auroc": a, "auprc": p})
    metrics["per_stratum"] = per_stratum
    metrics["macro_auroc"] = float(np.nanmean([s["auroc"] for s in per_stratum]))
    metrics["macro_auprc"] = float(np.nanmean([s["auprc"] for s in per_stratum]))
    return metrics, df


def collapse_unique_pair(row_df: pd.DataFrame, gt: pd.DataFrame, nonadd_col: str, epsilon_col: str, dataset: str) -> dict:
    """Collapse (pair, cell_type) rows to one row per coordinate pair. Collapse rule chosen here
    (see module docstring): label = any cell type flagged
    non-additive; T3 score = mean/max |epsilon_pred| across cell types; T2 uses the row (if any)
    carrying the official mpra_epsilon."""
    df = row_df.merge(gt, on="pair_id", how="left")
    if dataset == "siraj":
        # siraj pair_id = "<coord>_<cell_type>" (cell_type appended for uniqueness -- see
        # pair_common.load_pair_ground_truth); strip it to get back the coordinate pair.
        df["coord_pair"] = df["pair_id"].str.rsplit("_", n=1).str[0]
    else:
        # abell pair_id IS already the coordinate pair ("chrom1:pos1_chrom2:pos2"), no suffix to
        # strip -- rsplit here would wrongly cut off variant2's own coordinate.
        df["coord_pair"] = df["pair_id"]

    g = df.groupby("coord_pair")
    flag_any = g[nonadd_col].any()
    score_mean = g["epsilon_pred"].apply(lambda s: float(np.abs(s).mean()))
    score_max = g["epsilon_pred"].apply(lambda s: float(np.abs(s).max()))

    metrics = {"n_pairs": len(flag_any), "n_positives": int(flag_any.sum())}
    metrics["auroc_mean_abs"], metrics["auprc_mean_abs"] = detection_metrics(flag_any.to_numpy(), score_mean.to_numpy())
    metrics["auroc_max_abs"], metrics["auprc_max_abs"] = detection_metrics(flag_any.to_numpy(), score_max.to_numpy())

    eps_rows = df.dropna(subset=[epsilon_col]).drop_duplicates("coord_pair")
    if len(eps_rows) >= 3:
        metrics["spearman"] = float(spearmanr(eps_rows[epsilon_col], eps_rows["epsilon_pred"]).correlation)
        metrics["pearson"] = float(pearsonr(eps_rows[epsilon_col], eps_rows["epsilon_pred"])[0])
    else:
        metrics["spearman"] = metrics["pearson"] = float("nan")
    metrics["n_pairs_with_official_epsilon"] = int(len(eps_rows))

    out = pd.DataFrame({"coord_pair": flag_any.index, nonadd_col: flag_any.values,
                        "score_mean_abs_epsilon_pred": score_mean.values, "score_max_abs_epsilon_pred": score_max.values})
    return metrics, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["siraj", "abell"])
    ap.add_argument("--model", required=True, choices=["alphagenome", "enformer", "borzoi"])
    ap.add_argument("--single-variant-results-dir", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    bank = load_probe_bank(args.single_variant_results_dir, args.dataset, args.model)
    strata_available = sorted({k[0] for k in bank})
    print(f"loaded {len(bank)} persisted probes, strata={strata_available}", flush=True)

    meta, arrays = load_pair_embeddings(args.model, args.dataset)
    n_pairs = arrays["00"].shape[0]
    print(f"pair embeddings: {n_pairs} pairs, dim={arrays['00'].shape[1]}", flush=True)

    gt = pc.load_pair_ground_truth(args.dataset)
    gt = pc.filter_snv_pairs(gt)
    gt = pc.attach_group_fold(gt, args.dataset)
    gt = gt.loc[gt["group_fold_available"]].reset_index(drop=True)

    pair_order = meta.loc[meta.haplotype == "00"].sort_values("embedding_row")["pair_id"].tolist()
    fold_by_pair = meta.loc[meta.haplotype == "00"].sort_values("embedding_row").set_index("pair_id")["fold"]
    gt = gt.set_index("pair_id").loc[pair_order].reset_index()
    stratify = strata_available != ["ALL"]

    nonadd_col = ("siraj_non_additive_flag" if args.dataset == "siraj" else "abell_official_nonadditive_flag")
    epsilon_col = "mpra_epsilon"

    scored_df, missing = score_locus_held_out(bank, arrays, gt, pair_order, fold_by_pair, stratify)
    print(f"scored {len(scored_df)}/{n_pairs} pairs ({missing} skipped: no matching persisted probe)", flush=True)

    row_metrics, row_df = row_level_metrics(scored_df, gt, nonadd_col, epsilon_col)
    unique_metrics, unique_df = collapse_unique_pair(scored_df, gt, nonadd_col, epsilon_col, args.dataset)

    all_metrics = {"row_level": row_metrics, "unique_pair": unique_metrics}
    row_df.to_csv(args.output_dir / f"pair_transfer_row_level_{args.dataset}_{args.model}.tsv.gz",
                 sep="\t", index=False, compression="gzip")
    unique_df.to_csv(args.output_dir / f"pair_transfer_unique_pair_{args.dataset}_{args.model}.tsv.gz",
                     sep="\t", index=False, compression="gzip")
    with open(args.output_dir / f"pair_transfer_summary_{args.dataset}_{args.model}.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(json.dumps(all_metrics, indent=2))


if __name__ == "__main__":
    main()
