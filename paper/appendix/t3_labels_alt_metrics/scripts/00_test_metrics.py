#!/usr/bin/env python3
"""Unit checks for lib_gk against sklearn / Monte Carlo (run before trusting 02-04)."""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import ndcg_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_gk import auroc_w, cluster_weights, ndcg, ndcg_random  # noqa: E402

rng = np.random.default_rng(0)
worst = {"auroc": 0.0, "auroc_w": 0.0, "ndcg": 0.0, "ndcg_rand": 0.0}
for t in range(200):
    n = int(rng.integers(20, 400))
    y = rng.random(n) < rng.uniform(0.05, 0.5)
    if y.all() or (~y).all():
        continue
    s = np.round(rng.normal(size=n) + y * rng.uniform(0, 1), int(rng.integers(0, 3)))  # forces ties
    worst["auroc"] = max(worst["auroc"], abs(auroc_w(y, s, np.ones((1, n)))[0] - roc_auc_score(y, s)))
    w = rng.integers(0, 4, size=n).astype(float)
    if (w * y).sum() > 0 and (w * ~y).sum() > 0:
        worst["auroc_w"] = max(worst["auroc_w"], abs(auroc_w(y, s, w[None])[0] - roc_auc_score(y, s, sample_weight=w)))
    rel = rng.random(n) if t % 2 else y.astype(float)
    for k in (None, 10, 100):
        worst["ndcg"] = max(worst["ndcg"], abs(ndcg(rel, s, k) - ndcg_score(rel[None], s[None], k=k)))
    if t < 20:
        k = 50
        mc = np.mean([ndcg(rel, rng.permutation(n).astype(float), k) for _ in range(4000)])
        worst["ndcg_rand"] = max(worst["ndcg_rand"], abs(mc - ndcg_random(rel, k)))
from lib_gk import hits_at_k  # noqa: E402
for t in range(20):
    n = 200
    y = rng.random(n) < 0.2
    s = rng.integers(0, 15, n).astype(float)  # heavy ties
    k = int(rng.integers(5, 150))
    mc = np.mean([y[np.argsort(-(s + rng.random(n) * 1e-6))[:k]].sum() for _ in range(3000)])
    worst["hits_mc"] = max(worst.get("hits_mc", 0), abs(mc - hits_at_k(y, s, k)) / k)
    s2 = rng.normal(size=n)  # no ties -> exact
    assert hits_at_k(y, s2, k) == y[np.argsort(-s2)[:k]].sum()
assert worst["hits_mc"] < 0.01
W = cluster_weights(np.repeat(np.arange(30), 3), n_boot=50)
assert W.shape == (50, 90) and np.allclose(W.sum(1), 90) and (W.reshape(50, 30, 3).std(axis=2) == 0).all()
print(worst)
assert worst["auroc"] < 1e-10 and worst["auroc_w"] < 1e-10 and worst["ndcg"] < 1e-10 and worst["ndcg_rand"] < 0.01
print("all metric checks passed")
