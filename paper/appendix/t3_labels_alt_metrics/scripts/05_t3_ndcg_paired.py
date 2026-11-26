#!/usr/bin/env python3
"""Paired locus-group bootstrap of (model - 1/distance) for Siraj T3 AUROC, nNDCG, nNDCG@100 and precision@100
(binary official label), so claims about the distance baseline rest on paired, not overlapping marginal, CIs."""
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_gk import MODELS, auroc, ci, ndcg, ndcg_random, norm_ndcg  # noqa: E402

R = (_PT / "t3_labels_alt_metrics") / "results"
P = pd.read_csv(R / "siraj_pair_strata.tsv", sep="\t")
y = P["label"].astype(float).to_numpy()
codes, uq = pd.factorize(P["locus_group"])
members = [np.flatnonzero(codes == i) for i in range(len(uq))]
rng = np.random.default_rng(23)
boots = [np.concatenate([members[i] for i in rng.integers(0, len(uq), len(uq))]) for _ in range(1000)]


def metrics(rel, s):
    top = np.argsort(-s, kind="mergesort")[:100]
    return {"auroc": auroc(rel.astype(bool), s), "nndcg": norm_ndcg(ndcg(rel, s), ndcg_random(rel)),
            "nndcg@100": norm_ndcg(ndcg(rel, s, 100), ndcg_random(rel, 100)), "precision@100": rel[top].mean()}


rows = []
for r in ("zs", "lp"):
    d_pt = metrics(y, P[f"{r}_distance"].to_numpy())
    d_bs = [metrics(y[b], P[f"{r}_distance"].to_numpy()[b]) for b in boots]
    for m in MODELS:
        s = P[f"{r}_{m}"].to_numpy()
        pt = metrics(y, s)
        bs = [metrics(y[b], s[b]) for b in boots]
        for k in pt:
            diff = np.array([a[k] - c[k] for a, c in zip(bs, d_bs)])
            lo, hi = ci(diff)
            rows.append(dict(readout=r, model=m, metric=k, model_value=pt[k], distance_value=d_pt[k],
                             diff=pt[k] - d_pt[k], diff_ci_lo=lo, diff_ci_hi=hi))
out = pd.DataFrame(rows)
out.to_csv(R / "ndcg_t3_paired_vs_distance.tsv", sep="\t", index=False)
with pd.option_context("display.width", 200, "display.max_rows", 100):
    print(out.round(3).to_string(index=False))
