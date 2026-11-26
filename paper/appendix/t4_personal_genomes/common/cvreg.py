"""Vectorised repeated K-fold cross-validated OLS for many genes at once.

All genes share the same individual splits (identical splits for every model and every predictor set).
Predictor centring/scaling and coefficients are estimated on the training fold only.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def make_folds(n: int, k: int, repeats: int, seed: int) -> np.ndarray:
    """(repeats, n) fold labels 0..k-1, balanced, independent permutation per repeat."""
    rng = np.random.default_rng(seed)
    base = np.arange(n) % k
    return np.stack([rng.permutation(base) for _ in range(repeats)])


def cv_oof(y: np.ndarray, X: np.ndarray | None, folds: np.ndarray) -> np.ndarray:
    """Out-of-fold predictions.

    y: (G, N). X: (G, N, P) predictors (P may be 0 -> intercept-only). folds: (R, N).
    Returns (R, G, N).
    """
    G, N = y.shape
    P = 0 if X is None else X.shape[2]
    R = folds.shape[0]
    out = np.empty((R, G, N))
    for r in range(R):
        for k in np.unique(folds[r]):
            te = folds[r] == k
            tr = ~te
            ytr = y[:, tr]
            if P == 0:
                out[r][:, te] = ytr.mean(axis=1, keepdims=True)
                continue
            Xtr, Xte = X[:, tr, :], X[:, te, :]
            mu = Xtr.mean(axis=1, keepdims=True)
            sd = Xtr.std(axis=1, keepdims=True)
            sd = np.where(sd > 0, sd, 1.0)
            Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
            ymu = ytr.mean(axis=1, keepdims=True)
            XtX = np.einsum("gnp,gnq->gpq", Ztr, Ztr) + 1e-10 * np.eye(P)
            Xty = np.einsum("gnp,gn->gp", Ztr, ytr - ymu)
            beta = np.linalg.solve(XtX, Xty[..., None])[..., 0]  # (G, P)
            out[r][:, te] = ymu + np.einsum("gnp,gp->gn", Zte, beta)
    return out


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, np.ndarray]:
    """Held-out R2, Pearson, Spearman from pooled OOF predictions. y (G, N); pred (R, G, N) -> each (R, G)."""
    yc = y - y.mean(axis=1, keepdims=True)
    sst = (yc ** 2).sum(axis=1)
    r2 = 1 - ((y[None] - pred) ** 2).sum(axis=2) / sst[None]
    pc = pred - pred.mean(axis=2, keepdims=True)
    den = np.sqrt((pc ** 2).sum(axis=2) * sst[None])
    pear = np.where(den > 0, (pc * yc[None]).sum(axis=2) / np.where(den > 0, den, 1), 0.0)
    ry = rankdata(y, axis=1)
    rp = rankdata(pred, axis=2)
    ryc = ry - ry.mean(axis=1, keepdims=True)
    rpc = rp - rp.mean(axis=2, keepdims=True)
    den = np.sqrt((rpc ** 2).sum(axis=2) * (ryc ** 2).sum(axis=1)[None])
    spear = np.where(den > 0, (rpc * ryc[None]).sum(axis=2) / np.where(den > 0, den, 1), 0.0)
    return {"r2": r2, "pearson": pear, "spearman": spear}


def rowwise_spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman per row for (..., N) arrays."""
    ra, rb = rankdata(a, axis=-1), rankdata(b, axis=-1)
    ra = ra - ra.mean(axis=-1, keepdims=True)
    rb = rb - rb.mean(axis=-1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(-1) * (rb ** 2).sum(-1))
    return np.where(den > 0, (ra * rb).sum(-1) / np.where(den > 0, den, 1), np.nan)


def rowwise_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    den = np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1))
    return np.where(den > 0, (a * b).sum(-1) / np.where(den > 0, den, 1), np.nan)


def permute_rows(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    idx = rng.permuted(np.tile(np.arange(x.shape[1]), (x.shape[0], 1)), axis=1)
    return np.take_along_axis(x, idx, axis=1)
