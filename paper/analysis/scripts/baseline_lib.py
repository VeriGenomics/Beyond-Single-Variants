#!/usr/bin/env python
"""Shared helpers for the two epistasis baselines used across
22_combined_pairwise_scatter.py, 23_combined_epistasis_pr.py, and
28_pairwise_baselines.py:

  zero-interaction (the pure additive null, hat_epsilon = 0 for every pair)
  distance-only    (predict interaction from 1/|pos1 - pos2| alone)

Canonical, outcome-blind cross-validation folds are reused directly from
the linear-probing package's own single-variant probe splits (already used to
train/evaluate this project's linear-probing benchmark) rather than drawing
new random folds for this. Checked directly against every pairwise
population in this project (the continuous-scatter populations in
22_combined_pairwise_scatter.py and the larger pre-subsampling classification
populations in 23_combined_epistasis_pr.py, both datasets): every pair's two
variants land in the same canonical fold 100% of the time, so a pair's fold
is simply fold(variant1), verified equal to fold(variant2) rather than
assumed (`pair_fold` raises if this ever fails for a new population).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS_DIR = Path(
    str(Path(__file__).resolve().parents[2] / "linear_probing/splits")
)
N_SPLITS = 5

DISTANCE_KEY = "distance"
DISTANCE_LABEL = "Distance-only"
# Model-free baseline (score = 1/distance, no fitting) used by Figures 3/4 and Tables 1/A2.
DISTANCE_MF_LABEL = "1/Distance"
DISTANCE_COLOR = "#888888"
ZERO_KEY = "zero"
ZERO_LABEL = "Zero-interaction"


def load_variant_folds(dataset: str) -> pd.Series:
    df = pd.read_csv(SPLITS_DIR / f"{dataset}_probe_folds.tsv", sep="\t")
    return df.set_index("variant_id")["fold"]


def parse_pos(variant_id: str) -> int:
    return int(variant_id.split(":")[1])


def distance_feature(distance) -> np.ndarray:
    """Distance-only baseline feature: inverse inter-variant distance (bp)."""
    return 1.0 / np.asarray(distance, dtype=float)


def distance_score(variant1: pd.Series, variant2: pd.Series) -> np.ndarray:
    """Model-free 1/distance score for each pair (no fitting)."""
    return distance_feature(pair_distance(variant1, variant2))


def pair_distance(variant1: pd.Series, variant2: pd.Series) -> np.ndarray:
    pos1 = variant1.map(parse_pos)
    pos2 = variant2.map(parse_pos)
    return (pos1 - pos2).abs().to_numpy()


def pair_fold(variant1: pd.Series, variant2: pd.Series, folds: pd.Series) -> np.ndarray:
    f1 = variant1.map(folds)
    f2 = variant2.map(folds)
    if f1.isna().any() or f2.isna().any():
        raise ValueError("some variants are missing from the canonical fold assignment")
    if not (f1.to_numpy() == f2.to_numpy()).all():
        raise ValueError("a pair's two variants disagree on canonical fold -- fold(variant1) alone isn't safe here")
    return f1.to_numpy()


def oof_linear(feature: np.ndarray, target: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Out-of-fold 1-feature linear regression: fit on folds != k, predict fold k."""
    pred = np.full(len(feature), np.nan)
    for k in np.unique(fold):
        train = fold != k
        test = fold == k
        if train.sum() < 2:
            pred[test] = np.nanmean(target[train]) if train.sum() else 0.0
            continue
        slope, intercept = np.polyfit(feature[train], target[train], 1)
        pred[test] = slope * feature[test] + intercept
    return pred


def oof_logistic(feature: np.ndarray, label: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Out-of-fold 1-feature logistic regression: fit on folds != k, predict
    P(positive) for fold k. Imports sklearn lazily so modules that only need
    `oof_linear` (no sklearn dependency) can still import this file."""
    from sklearn.linear_model import LogisticRegression

    pred = np.full(len(feature), np.nan)
    x = feature.reshape(-1, 1)
    for k in np.unique(fold):
        train = fold != k
        test = fold == k
        y_train = label[train]
        if test.sum() == 0:
            continue
        if len(np.unique(y_train)) < 2:
            pred[test] = y_train.mean() if len(y_train) else 0.5
            continue
        clf = LogisticRegression()
        clf.fit(x[train], y_train)
        pred[test] = clf.predict_proba(x[test])[:, 1]
    return pred


def mae_rmse(y_true, y_pred) -> tuple:
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    err = err[~np.isnan(err)]
    return float(np.abs(err).mean()), float(np.sqrt((err ** 2).mean()))
