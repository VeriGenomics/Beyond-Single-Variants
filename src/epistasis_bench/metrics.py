"""Metric definitions used throughout the benchmark."""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def spearman(y_true, y_pred) -> float:
    return float(spearmanr(np.asarray(y_true, float), np.asarray(y_pred, float))[0])


def auroc(labels, scores) -> float:
    return float(roc_auc_score(np.asarray(labels, bool), np.asarray(scores, float)))


def average_precision(labels, scores) -> float:
    return float(average_precision_score(np.asarray(labels, bool), np.asarray(scores, float)))


def mean_abs_per_element_spearman(effect, pred, element, min_n: int = 10) -> float:
    """Kircher T1: mean over elements (with >= min_n variants) of |Spearman rho|."""
    df = pd.DataFrame({"y": np.asarray(effect, float), "p": np.asarray(pred, float), "e": np.asarray(element)})
    vals = [abs(spearman(g["y"], g["p"])) for _, g in df.groupby("e", sort=True) if len(g) >= min_n]
    return float(np.mean(vals)) if vals else float("nan")


def cluster_bootstrap_ci(
    stat: Callable[[np.ndarray], float],
    groups,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile CI of `stat(row_index)` under resampling of whole clusters (locus groups).

    `stat` receives an integer index array into the evaluation table (rows of resampled
    clusters, with repetition) and returns the metric on those rows.
    """
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[k] for k in pick])
        try:
            vals[b] = stat(idx)
        except ValueError:  # e.g. a resample with a single class for AUROC
            vals[b] = np.nan
    lo, hi = np.nanquantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def maybe_ci(stat, groups, n_boot: int, seed: int = 0) -> Optional[tuple[float, float]]:
    return cluster_bootstrap_ci(stat, groups, n_boot=n_boot, seed=seed) if n_boot else None
