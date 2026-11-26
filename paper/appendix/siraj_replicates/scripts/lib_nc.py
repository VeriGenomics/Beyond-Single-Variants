"""Shared helpers: cluster bootstrap, variance decomposition, REML tau^2, correlations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

N_BOOT = 2000
SEED = 20261106
CELL_ORDER = ["K562", "HepG2", "SK-N-SH", "HCT116", "A549"]


def cluster_index(clusters) -> tuple[np.ndarray, int]:
    codes, uniq = pd.factorize(pd.Series(clusters), sort=True)
    return codes.astype(int), len(uniq)


def boot_cluster_weights(codes: np.ndarray, n_clusters: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """(n_boot, n_units) integer frequency weights from resampling clusters with replacement."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    cl_counts = np.zeros((n_boot, n_clusters), dtype=np.int32)
    for b in range(n_boot):
        cl_counts[b] = np.bincount(draws[b], minlength=n_clusters)
    return cl_counts[:, codes]


def wvar(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Unbiased frequency-weighted variance; w may be (n,) or (B, n)."""
    n = w.sum(axis=-1)
    m = (w * x).sum(axis=-1) / n
    ss = (w * x**2).sum(axis=-1) - n * m**2
    return ss / (n - 1)


def decompose(x: np.ndarray, se: np.ndarray, w: np.ndarray | None = None) -> dict:
    if w is None:
        w = np.ones_like(x)
    obs = wvar(x, w)
    noise = (w * se**2).sum(axis=-1) / w.sum(axis=-1)
    sig = obs - noise
    rel = sig / obs
    return {"observed_var": obs, "noise_var": noise, "signal_var": sig, "reliability": rel}


def reml_tau2(x: np.ndarray, se: np.ndarray, w: np.ndarray | None = None, iters: int = 100) -> float:
    """REML tau^2 for x_i ~ N(mu, tau^2 + se_i^2) with frequency weights (Fisher scoring, tau^2 >= 0)."""
    if w is None:
        w = np.ones_like(x)
    v = se**2
    obs = wvar(x, w)
    tau2 = max(float(obs - np.average(v, weights=w)), 1e-4)
    for _ in range(iters):
        wi = w / (tau2 + v)
        mu = (wi * x).sum() / wi.sum()
        r2 = (x - mu) ** 2
        # REML score and information
        s = 0.5 * ((w * r2 / (tau2 + v) ** 2).sum() - (w / (tau2 + v)).sum() + (w / (tau2 + v) ** 2).sum() / wi.sum())
        info = 0.5 * (w / (tau2 + v) ** 2).sum()
        step = s / info
        new = max(tau2 + step, 0.0)
        if abs(new - tau2) < 1e-10:
            tau2 = new
            break
        tau2 = new
    return float(tau2)


def ci(a, lo=2.5, hi=97.5):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(a, lo)), float(np.percentile(a, hi)))


def pearson(x, y) -> float:
    x = np.asarray(x, float) - np.mean(x)
    y = np.asarray(y, float) - np.mean(y)
    return float((x * y).sum() / np.sqrt((x**2).sum() * (y**2).sum()))


def spearman(x, y) -> float:
    return pearson(rankdata(x), rankdata(y))


def wcorr(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted Pearson for (B, n) weights."""
    n = w.sum(axis=-1)
    mx = (w * x).sum(axis=-1) / n
    my = (w * y).sum(axis=-1) / n
    sxy = (w * x * y).sum(axis=-1) / n - mx * my
    sxx = (w * x * x).sum(axis=-1) / n - mx**2
    syy = (w * y * y).sum(axis=-1) / n - my**2
    return sxy / np.sqrt(sxx * syy)


def boot_corrs(x, y, codes, n_clusters, method="pearson", n_boot=N_BOOT, seed=SEED):
    """Cluster-bootstrap distribution of Pearson or Spearman (ranks recomputed within each resample)."""
    W = boot_cluster_weights(codes, n_clusters, n_boot, seed)
    if method == "pearson":
        return wcorr(np.asarray(x, float), np.asarray(y, float), W)
    out = np.empty(n_boot)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    for b in range(n_boot):
        idx = np.repeat(np.arange(len(x)), W[b])
        out[b] = spearman(x[idx], y[idx])
    return out
