#!/usr/bin/env python3
"""Check of the inversion-predictor result for the primary model (siraj_anchored, GLS, shared sigmoid; full-data 5-fold CV).

The predictor yhat11 = g(g^-1 y10 + g^-1 y01 - g^-1 y00) is recomputed independently from the stored fold parameters and
compared with results/cv_eval/oof_units.tsv.gz. Then:
  * improvement vs additive, locus-bootstrap CI with 5 different seeds (Monte Carlo stability of the CI ends);
  * precision-weighted improvement (from 05's metrics.tsv);
  * clipping-delta sensitivity (stored eps_residual_delta* columns);
  * concentration of the excess squared error (top 10 / 50 / 1% of units) and improvement without the 10 worst units;
  * improvement by REF-activity quintile (within cell type).
Nothing outside results/convergence_audit/ is written. Output: results/convergence_audit/inversion_fragility.tsv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import lib_ge as ge
from lib_io import RES

OUT = RES / "convergence_audit"


def main():
    rows = []

    def add(metric, value, lo=np.nan, hi=np.nan, note=""):
        rows.append({"metric": metric, "value": value, "ci_lo": lo, "ci_hi": hi, "note": note})

    m = pd.read_csv(RES / "cv_eval" / "metrics.tsv", sep="\t")
    k = (m.table == "siraj_anchored") & (m.weighting == "gls") & (m.scope == "shared") & (m.link == "sigmoid")
    r = m.loc[k].iloc[0]
    add("improvement (metrics.tsv)", r.improvement, r.improvement_lo, r.improvement_hi, "05 locus bootstrap")
    add("improvement precision-weighted (metrics.tsv)", r.improvement_precw, r.improvement_precw_lo, r.improvement_precw_hi,
        "w = 1/Var(eps)")

    o = pd.read_csv(RES / "cv_eval" / "oof_units.tsv.gz", sep="\t", low_memory=False)
    o = o[(o.table == "siraj_anchored") & (o.weighting == "gls") & (o.scope == "shared") & (o.link == "sigmoid")].copy()
    assert o.unit_id.is_unique
    Y = o[["y00", "y10", "y01", "y11"]].to_numpy()
    yh = np.empty(len(o))
    for f in range(5):
        fr = [x for x in json.load(open(RES / "cv" / "siraj_anchored" / "gls" / f"fold{f}.json"))["fits"]
              if x["scope"] == "shared" and x["cell"] == "all" and x["link"] == "sigmoid"][0]
        lk = ge.SigmoidLink(fr["params"]["L"], fr["params"]["U"])
        mk = (o.fold == f).to_numpy()
        Z, _ = lk.ginv_np(Y[mk], 1e-3)
        yh[mk] = lk.g_np(Z[:, 1] + Z[:, 2] - Z[:, 0])
    e_add = Y[:, 3] - (Y[:, 1] + Y[:, 2] - Y[:, 0])
    e_g = Y[:, 3] - yh
    add("max |yhat11 recomputed - stored|", float(np.abs(yh - o.yhat11_global).max()))
    add("max |eps_raw recomputed - stored|", float(np.abs(e_add - o.eps_raw).max()))
    imp = 1 - np.sum(e_g ** 2) / np.sum(e_add ** 2)
    add("improvement (recomputed)", imp)

    loci, inv = np.unique(o.locus_id, return_inverse=True)
    a, b = np.bincount(inv, e_g ** 2), np.bincount(inv, e_add ** 2)
    for seed in [1, 2, 3, 4, 5]:
        rng = np.random.default_rng(seed)
        W = np.stack([np.bincount(rng.integers(0, len(loci), len(loci)), minlength=len(loci)) for _ in range(2000)])
        bs = 1 - (W @ a) / (W @ b)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        add(f"improvement locus bootstrap seed {seed}", imp, lo, hi, f"2000 resamples of {len(loci)} loci")

    for dl in [1e-4, 1e-3, 1e-2]:
        c = f"eps_residual_delta{dl}" if dl != 1e-3 else "eps_residual"
        if c in o.columns:
            add(f"improvement clip delta={dl:g}", 1 - np.sum(o[c] ** 2) / np.sum(o.eps_raw ** 2))

    d = e_g ** 2 - e_add ** 2
    s = np.argsort(-d)
    n1 = len(o) // 100
    add("excess SSE total", float(d.sum()))
    for nm, kk in [("10 units", 10), ("50 units", 50), (f"top 1% ({n1} units)", n1)]:
        add(f"share of excess SSE from worst {nm}", float(d[s[:kk]].sum() / d.sum()))
    keep = np.ones(len(o), bool)
    keep[s[:10]] = False
    add("improvement excluding 10 worst units", 1 - np.sum(e_g[keep] ** 2) / np.sum(e_add[keep] ** 2))
    add("worst-10 units: median REF-activity quintile",
        float(np.median(o.groupby("cell_type")["y00"].transform(lambda x: pd.qcut(x, 5, labels=False)).to_numpy()[s[:10]] + 1)))

    q = o.groupby("cell_type")["y00"].transform(lambda x: pd.qcut(x, 5, labels=False)).to_numpy()
    for j in range(5):
        mk = q == j
        add(f"improvement REF quintile {j + 1}", 1 - np.sum(e_g[mk] ** 2) / np.sum(e_add[mk] ** 2), note=f"n={mk.sum()}")

    t = pd.DataFrame(rows)
    t.to_csv(OUT / "inversion_fragility.tsv", sep="\t", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
