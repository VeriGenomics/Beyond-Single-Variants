"""Shared helpers: cluster-bootstrap weights, fast weighted AUROC, NDCG with closed-form random expectation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

N_BOOT = 2000
SEED = 20261110
MODELS = ["enformer", "borzoi", "alphagenome", "nt", "evo2"]
PREDICTORS = MODELS + ["distance"]
LABEL = {"enformer": "Enformer", "borzoi": "Borzoi", "alphagenome": "AlphaGenome", "nt": "NT", "evo2": "Evo 2",
         "distance": "1/distance"}
COLOR = {"enformer": "#2a78d6", "borzoi": "#eb6834", "alphagenome": "#1baf7a", "nt": "#eda100", "evo2": "#e87ba4",
         "distance": "#888888"}


def cluster_weights(groups, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """(n_boot, n) integer frequency weights from resampling clusters (locus groups) with replacement."""
    codes, uniq = pd.factorize(pd.Series(groups), sort=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    cnt = np.zeros((n_boot, len(uniq)), dtype=np.float64)
    for b in range(n_boot):
        cnt[b] = np.bincount(draws[b], minlength=len(uniq))
    return cnt[:, codes]


def auroc_w(y: np.ndarray, s: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Mann-Whitney AUROC (ties = 1/2) for every row of a weight matrix W (B, n). Returns (B,)."""
    y = np.asarray(y, bool)
    W = np.atleast_2d(W).astype(float)
    uniq, inv = np.unique(np.asarray(s, float), return_inverse=True)
    Mt = sparse.csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(len(uniq), len(inv)))  # (G, n)
    gneg = np.asarray(Mt @ (W * (~y)).T).T  # (B, G) negative weight per tied-score block
    gpos = np.asarray(Mt @ (W * y).T).T
    below = np.cumsum(gneg, axis=1) - gneg
    num = (gpos * (below + 0.5 * gneg)).sum(axis=1)
    den = gpos.sum(axis=1) * gneg.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def auroc(y, s) -> float:
    return float(auroc_w(y, s, np.ones((1, len(y))))[0])


def ci(x: np.ndarray, lo: float = 2.5, hi: float = 97.5) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, lo)), float(np.percentile(x, hi))) if len(x) else (np.nan, np.nan)


def _discounts(n: int) -> np.ndarray:
    return 1.0 / np.log2(np.arange(2, n + 2))


def ndcg(rel: np.ndarray, score: np.ndarray, k: int | None = None) -> float:
    """NDCG@k, linear gain, ties in `score` averaged (same convention as sklearn.metrics.ndcg_score)."""
    rel = np.asarray(rel, float)
    score = np.asarray(score, float)
    n = len(rel)
    k = n if k is None else min(k, n)
    disc = _discounts(n)
    disc[k:] = 0.0
    # tie-averaged DCG: within a block of tied scores every item receives the block's mean discount
    order = np.argsort(-score, kind="mergesort")
    s_sorted, r_sorted = score[order], rel[order]
    start = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    counts = np.diff(np.r_[start, n])
    dcg = float((np.add.reduceat(r_sorted, start) / counts * np.add.reduceat(disc, start)).sum())
    idcg = (np.sort(rel)[::-1] * disc).sum()
    return float(dcg / idcg) if idcg > 0 else np.nan


def hits_at_k(y: np.ndarray, score: np.ndarray, k: int) -> float:
    """Tie-aware expected number of positives in the top k: the tied block straddling rank k contributes
    (slots left) x (its positive fraction), i.e. the expectation over random tie-breaking."""
    y = np.asarray(y, float)
    score = np.asarray(score, float)
    n = len(y)
    order = np.argsort(-score, kind="mergesort")
    s_sorted, y_sorted = score[order], y[order]
    start = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    counts = np.diff(np.r_[start, n])
    pos = np.add.reduceat(y_sorted, start)
    slots = np.clip(k - start, 0, counts)
    return float((pos / counts * slots).sum())


def ndcg_random(rel: np.ndarray, k: int | None = None) -> float:
    """Expected NDCG@k of a uniformly random ranking: mean(rel) * sum_{i<=k} d_i / IDCG@k."""
    rel = np.asarray(rel, float)
    n = len(rel)
    k = n if k is None else min(k, n)
    disc = _discounts(n)
    disc[k:] = 0.0
    idcg = (np.sort(rel)[::-1] * disc).sum()
    return float(rel.mean() * disc.sum() / idcg) if idcg > 0 else np.nan


def norm_ndcg(v: float, rnd: float) -> float:
    """Chance-normalised NDCG: 0 = random ranking, 1 = ideal ranking."""
    return (v - rnd) / (1.0 - rnd)
