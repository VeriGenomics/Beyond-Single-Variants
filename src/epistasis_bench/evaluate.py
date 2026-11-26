"""Task definitions T1-T3 and the inverse-distance baseline.

T1  single-variant regression: Spearman rho between predicted and measured allelic effects,
    over all units and over the study's significant subset. Kircher: mean over elements of the
    per-element |rho| (elements with >= 10 variants).
T2  interaction regression: Spearman rho between the predicted contrast
    I = S_AB - S_A - S_B + S_REF and the measured epsilon (ref/alt coded) on the T2 rows
    (`t2_target` not missing: Siraj 143 non-additive pairs, Abell all 1,673 pairs).
T3  non-additive pair detection: one unit per unordered variant pair; label = called
    non-additive in any assayed cell type; score = max |I| over that pair's rows. A model may use a
    separate detection score for T3 (the zero-shot track-model baselines do; see predictions/README.md).
    AUROC and average precision at natural prevalence.

Confidence intervals: percentile intervals from resampling locus groups (cluster bootstrap).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M
from .data import pair_key


# ------------------------------------------------------------------ T1

def evaluate_single_variant(task: pd.DataFrame, pred, dataset: str, n_boot: int = 0, seed: int = 0) -> list[dict]:
    pred = np.asarray(pred, float)
    if np.isnan(pred).any():
        raise ValueError(f"{int(np.isnan(pred).sum())} of {len(pred)} {dataset} T1 units have no prediction")
    y = task["effect"].to_numpy(float)
    sig = task["is_sig"].to_numpy(bool)
    groups = task["locus_group"].to_numpy()
    out = []
    for subset, mask in [("all", np.ones(len(task), bool)), ("significant", sig)]:
        idx = np.flatnonzero(mask)
        if dataset == "kircher":
            el = task["element"].to_numpy()
            stat = lambda i: M.mean_abs_per_element_spearman(y[i], pred[i], el[i])  # noqa: E731
            metric = "mean_abs_element_spearman"
        else:
            stat = lambda i: M.spearman(y[i], pred[i])  # noqa: E731
            metric = "spearman"
        ci = M.maybe_ci(lambda b: stat(idx[b]), groups[idx], n_boot, seed)
        out.append(_row(dataset, "T1", subset, metric, stat(idx), len(idx), ci))
    return out


# ------------------------------------------------------------------ T2 / T3

def pair_units(task: pd.DataFrame, pred) -> pd.DataFrame:
    """Collapse pair x cell-type rows to one T3 unit per unordered pair."""
    d = task.assign(_pk=pair_key(task["variant1"], task["variant2"]), _abs=np.abs(np.asarray(pred, float)))
    return d.groupby("_pk", sort=True).agg(
        label=("is_nonadditive", "max"), score=("_abs", "max"), distance=("distance", "first"),
        locus_group=("locus_group", "first"), fold=("fold", "first")).reset_index()


def evaluate_pairs(task: pd.DataFrame, pred, dataset: str, n_boot: int = 0, seed: int = 0, pred_t3=None) -> list[dict]:
    """T2 on `pred`; T3 on `pred_t3` if given (a separate detection score), otherwise on `pred`."""
    pred = np.asarray(pred, float)
    pred_t3 = pred if pred_t3 is None else np.asarray(pred_t3, float)
    for name, p in [("T2/T3", pred), ("T3", pred_t3)]:
        if np.isnan(p).any():
            raise ValueError(f"{int(np.isnan(p).sum())} of {len(p)} {dataset} pair rows have no {name} prediction")
    out = []
    t2 = task["t2_target"].notna().to_numpy()
    y2, p2, g2 = task["t2_target"].to_numpy(float)[t2], pred[t2], task["locus_group"].to_numpy()[t2]
    ci = M.maybe_ci(lambda i: M.spearman(y2[i], p2[i]), g2, n_boot, seed)
    out.append(_row(dataset, "T2", "t2_pairs", "spearman", M.spearman(y2, p2), int(t2.sum()), ci))

    u = pair_units(task, pred_t3)
    lab, sc, gu = u["label"].to_numpy(bool), u["score"].to_numpy(float), u["locus_group"].to_numpy()
    for name, fn in [("auroc", M.auroc), ("average_precision", M.average_precision)]:
        ci = M.maybe_ci(lambda i: fn(lab[i], sc[i]), gu, n_boot, seed)
        out.append(_row(dataset, "T3", "all_pairs", name, fn(lab, sc), len(u), ci, prevalence=float(lab.mean())))
    return out


# ------------------------------------------------------------------ 1/distance baseline

def _oof_linear(x, y, fold):
    pred = np.full(len(x), np.nan)
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        if tr.sum() < 2:
            pred[te] = np.nanmean(y[tr]) if tr.sum() else 0.0
            continue
        slope, intercept = np.polyfit(x[tr], y[tr], 1)
        pred[te] = slope * x[te] + intercept
    return pred


def _oof_logistic(x, y, fold):
    from sklearn.linear_model import LogisticRegression

    pred = np.full(len(x), np.nan)
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        if te.sum() == 0:
            continue
        if len(np.unique(y[tr])) < 2:
            pred[te] = y[tr].mean() if tr.sum() else 0.5
            continue
        pred[te] = LogisticRegression().fit(x[tr].reshape(-1, 1), y[tr]).predict_proba(x[te].reshape(-1, 1))[:, 1]
    return pred


def evaluate_distance_baseline(task: pd.DataFrame, dataset: str, readout: str, n_boot: int = 0, seed: int = 0) -> list[dict]:
    """zero_shot: rank by 1/distance. linear_probe: one-feature out-of-fold linear (T2) /
    logistic (T3) regression on 1/distance with the benchmark's locus-grouped folds."""
    out = []
    t2 = task[task["t2_target"].notna()]
    x2 = 1.0 / t2["distance"].to_numpy(float)
    y2 = t2["t2_target"].to_numpy(float)
    s2 = x2 if readout == "zero_shot" else _oof_linear(x2, y2, t2["fold"].to_numpy())
    ci = M.maybe_ci(lambda i: M.spearman(y2[i], s2[i]), t2["locus_group"].to_numpy(), n_boot, seed)
    out.append(_row(dataset, "T2", "t2_pairs", "spearman", M.spearman(y2, s2), len(t2), ci))

    u = pair_units(task, np.zeros(len(task)))
    lab = u["label"].to_numpy(bool)
    x3 = 1.0 / u["distance"].to_numpy(float)
    s3 = x3 if readout == "zero_shot" else _oof_logistic(x3, lab.astype(int), u["fold"].to_numpy())
    for name, fn in [("auroc", M.auroc), ("average_precision", M.average_precision)]:
        ci = M.maybe_ci(lambda i: fn(lab[i], s3[i]), u["locus_group"].to_numpy(), n_boot, seed)
        out.append(_row(dataset, "T3", "all_pairs", name, fn(lab, s3), len(u), ci, prevalence=float(lab.mean())))
    return out


def _row(dataset, task, subset, metric, value, n, ci=None, **extra) -> dict:
    r = {"dataset": dataset, "task": task, "subset": subset, "metric": metric, "value": value, "n": n,
         "ci_low": ci[0] if ci else np.nan, "ci_high": ci[1] if ci else np.nan}
    r.update(extra)
    return r
