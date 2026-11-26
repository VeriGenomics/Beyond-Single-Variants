#!/usr/bin/env python
"""Summary table for the two epistasis baselines added to this project's
pairwise-interaction figures (see baseline_lib.py):

  zero          -- the pure additive null, hat_epsilon = 0 for every pair
                   (already drawn as the existing prevalence/chance dashed
                   line in every PR/ROC panel; not added as its own scatter
                   column since correlation is undefined for a constant
                   predictor)
  distance      -- 1/|pos1 - pos2|, out-of-fold linear regression
                   (continuous) / logistic regression (classification), on
                   the canonical folds reused from
                   the linear-probing package's own single-variant probe
                   splits (see baseline_lib.py's docstring)

against the 5 real models (Enformer, Borzoi, AlphaGenome, NT, Evo2),
reusing the exact functions and matched populations already built by
22_combined_pairwise_scatter.py (continuous scatter) and
23_combined_epistasis_pr.py (PR/ROC classification) -- imported via
importlib, the same cross-script-reuse convention as
27_hierarchy_gap_modality_balanced.py.

Continuous and classification metrics come from two genuinely different
populations for the same (dataset, readout) -- e.g. Abell zero-shot is
N=1,783 pairs for the continuous scatter (every scored pair) but N=190 for
classification (10%-prevalence-subsampled candidate pool, see
23_combined_epistasis_pr.py's module docstring). Rather than silently
blending those into one ambiguous "N" column, this table keeps them as
separate n_continuous / n_classification columns.

Run with the `analysis` env (sklearn, for the classification logistic baseline
via 23_combined_epistasis_pr.py):
  ${CONDA_ENVS}/analysis/bin/python 28_pairwise_baselines.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from baseline_lib import DISTANCE_KEY, ZERO_KEY, mae_rmse, oof_linear, pair_fold
from common import MODEL_ORDER, TABLES, corr_stats
from common_sets import load_official_pairs, pair_keys, pair_row_keys


def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


mod22 = load_script("pairwise_scatter_base", "22_combined_pairwise_scatter.py")
mod23 = load_script("pairwise_pr_roc_base", "23_combined_epistasis_pr.py")

READOUT_COLUMNS = {
    "zero_shot": ("I_exp_fallback", "prediction"),
    "linear_probe": ("epsilon_exp", "epsilon_pred"),
}


def build_continuous_rows() -> dict:
    """Identical rows to Figure 3 (22_combined_pairwise_scatter.build_rows)."""
    row1, row2, _, row3, row4 = mod22.build_rows()
    return {
        ("abell", "zero_shot"): row1,
        ("abell", "linear_probe"): row2,
        ("siraj", "zero_shot"): row3,
        ("siraj", "linear_probe"): row4,
    }


def continuous_metrics(dataset: str, readout: str, rows: dict, folds: pd.Series) -> list:
    y_col, pred_col = READOUT_COLUMNS[readout]
    canonical = rows[MODEL_ORDER[0]]
    n = len(canonical)
    measured = canonical[y_col].to_numpy(float)
    _, rmse_zero = mae_rmse(measured, 0.0)

    out = []

    mae, rmse = mae_rmse(measured, 0.0)
    out.append({
        "dataset": dataset, "readout": readout, "predictor": ZERO_KEY, "n_continuous": n,
        "spearman": float("nan"), "pearson": float("nan"), "mae": mae, "rmse": rmse,
        "delta_rmse_vs_zero": rmse_zero - rmse,
    })

    oof = mod22.distance_oof_prediction(canonical[["variant1", "variant2", y_col]], y_col, folds)
    st = corr_stats(measured, oof)
    mae, rmse = mae_rmse(measured, oof)
    out.append({
        "dataset": dataset, "readout": readout, "predictor": DISTANCE_KEY, "n_continuous": n,
        "spearman": st["spearman_rho"], "pearson": st["pearson_r"], "mae": mae, "rmse": rmse,
        "delta_rmse_vs_zero": rmse_zero - rmse,
    })

    for model in MODEL_ORDER:
        x = rows[model][y_col].to_numpy(float)
        y_raw = rows[model][pred_col].to_numpy(float)
        # Spearman/Pearson stay on the model's own raw score (scale-free, so
        # raw is fine). MAE/RMSE do NOT: a model's raw score lives on its own
        # arbitrary native scale (e.g. NT's zero-shot scores span roughly
        # [-3, 3] vs. AlphaGenome's [-0.4, 0.4]), so comparing raw-scale
        # MAE/RMSE across models mostly measures scale mismatch, not
        # explained variance. Calibrate first: OOF-fit
        # `epsilon_exp ~ intercept + raw_score` on the same canonical folds
        # distance already uses, predict held-out folds only, then compute
        # MAE/RMSE against that calibrated prediction -- same treatment as
        # distance, so the RMSE comparison is fair across all predictors.
        model_fold = pair_fold(rows[model]["variant1"], rows[model]["variant2"], folds)
        calibrated = oof_linear(y_raw, x, model_fold)
        st = corr_stats(x, y_raw)
        _, rmse_zero_model = mae_rmse(x, 0.0)
        mae, rmse = mae_rmse(x, calibrated)
        out.append({
            "dataset": dataset, "readout": readout, "predictor": model, "n_continuous": len(rows[model]),
            "spearman": st["spearman_rho"], "pearson": st["pearson_r"], "mae": mae, "rmse": rmse,
            "delta_rmse_vs_zero": rmse_zero_model - rmse,
        })
    return out


def distance_diagnostics(dataset: str):
    """Why is distance-only strong on Siraj but below chance on Abell? Two
    univariate relationships, computed on this dataset's own full zero-shot
    candidate population (every scored pair, before any cross-model
    matching -- maximum power for this diagnostic, which is about the
    dataset's own geometry, not about comparing models):
      - distance vs |measured epsilon|   -- does distance predict effect *size*?
      - distance vs the binary epistasis-positive label -- does distance
        predict *being called* non-additive, and in which direction?
    """
    df = mod23.load_zeroshot_all_models(dataset).dropna(subset=["distance", "I_exp_fallback", "label_epistatic"])
    df["pkey"] = [tuple(sorted(t)) for t in zip(df["variant1"], df["variant2"])]
    if dataset == "siraj":
        row_keys = pair_row_keys(dataset)
        df = df[[(k, ct) in row_keys for k, ct in zip(df["pkey"], df["cell_type"])]]
    else:
        df = df[df["pkey"].isin(pair_keys(dataset))]
    df = df.groupby("pkey").agg(distance=("distance", "first"), label_epistatic=("label_epistatic", "max"),
                                I_exp_fallback=("I_exp_fallback", lambda x: x.abs().max()))
    distance = df["distance"].to_numpy(float)
    abs_epsilon = df["I_exp_fallback"].abs().to_numpy(float)
    label = df["label_epistatic"].to_numpy(bool)

    rho_abs, p_abs = stats.spearmanr(distance, abs_epsilon)
    rho_label, p_label = stats.spearmanr(distance, label.astype(int))
    auroc_raw = roc_auc_score(label, distance)

    summary = {
        "dataset": dataset, "n": len(df),
        "spearman_distance_vs_abs_epsilon": rho_abs, "p_distance_vs_abs_epsilon": p_abs,
        "spearman_distance_vs_label": rho_label, "p_distance_vs_label": p_label,
        "auroc_raw_distance_vs_label": auroc_raw,
        "mean_distance_positive": float(distance[label].mean()), "mean_distance_negative": float(distance[~label].mean()),
    }

    bins = pd.qcut(distance, q=5, duplicates="drop")
    binned = (
        pd.DataFrame({"bin": bins, "distance": distance, "label": label})
        .groupby("bin", observed=True)
        .agg(n=("label", "size"), dist_min=("distance", "min"), dist_max=("distance", "max"),
             dist_mean=("distance", "mean"), prevalence=("label", "mean"))
        .reset_index(drop=True)
    )
    binned.insert(0, "dataset", dataset)
    return summary, binned


def main() -> None:
    continuous_rows = build_continuous_rows()
    folds = {"abell": mod22.load_variant_folds("abell"), "siraj": mod22.load_variant_folds("siraj")}

    cont_records = []
    for (dataset, readout), rows in continuous_rows.items():
        cont_records.extend(continuous_metrics(dataset, readout, rows, folds[dataset]))
    cont_df = pd.DataFrame(cont_records)

    curves = mod23.load_all_curves()
    class_records = []
    for (dataset, readout), per_model in curves.items():
        for predictor, c in per_model.items():
            class_records.append({
                "dataset": dataset, "readout": readout, "predictor": predictor,
                "n_classification": c["n"], "auroc": c["auroc"], "aupr": c["ap"],
            })
    class_df = pd.DataFrame(class_records)

    out_df = cont_df.merge(class_df, on=["dataset", "readout", "predictor"], how="outer")
    out_df = out_df[[
        "dataset", "readout", "predictor", "n_continuous", "n_classification",
        "spearman", "pearson", "mae", "rmse", "delta_rmse_vs_zero", "auroc", "aupr",
    ]]
    out_df = out_df.sort_values(["dataset", "readout", "predictor"]).reset_index(drop=True)

    print(out_df.to_string(index=False))
    out_path = TABLES / "pairwise_baseline_summary.tsv"
    out_df.to_csv(out_path, sep="\t", index=False)
    print(f"Wrote {out_path}")

    summaries, binned_frames = [], []
    for dataset in ["abell", "siraj"]:
        summary, binned = distance_diagnostics(dataset)
        summaries.append(summary)
        binned_frames.append(binned)
    summary_df = pd.DataFrame(summaries)
    binned_df = pd.concat(binned_frames, ignore_index=True)

    print()
    print(summary_df.to_string(index=False))
    print()
    print(binned_df.to_string(index=False))

    summary_path = TABLES / "pairwise_distance_diagnostic_summary.tsv"
    bins_path = TABLES / "pairwise_distance_diagnostic_bins.tsv"
    summary_df.to_csv(summary_path, sep="\t", index=False)
    binned_df.to_csv(bins_path, sep="\t", index=False)
    print(f"Wrote {summary_path}")
    print(f"Wrote {bins_path}")


if __name__ == "__main__":
    main()
