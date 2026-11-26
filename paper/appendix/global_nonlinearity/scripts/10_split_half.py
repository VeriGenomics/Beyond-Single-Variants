#!/usr/bin/env python3
"""Noise-independent replication on count-level replicate halves (estimator from 02; third estimator, all units).

For replicate split s and direction (A->B, B->A): outer 5-fold locus-grouped CV as in the main analysis. g is fitted on the
training units' FIT-half activities (all 4 haplotypes; GLS with half-data covariance = count-level full-data cov / f_half);
held-out prediction yhat11 uses the FIT half's (y00, y10, y01); the target y11 and eps come from the OTHER half.
Noise in predictors and target is therefore independent, so neither the regression-to-the-mean artefact of the diagnostic plot
nor shared-noise inflation of corr(eps_raw, eps_global) can occur. Links: linear, sigmoid, ispline (fixed 5 knots, lambda 1e-2).
Metrics per split: MSE(y11_other - yhat), improvement vs additive, Pearson/Spearman(eps_global[fit half], eps_raw[other half]),
R2 of eps_raw[other] explained by eps_global[fit] (uncentred and centred).
Usage: 10_split_half.py --split s   (array); 10_split_half.py --combine
"""
from __future__ import annotations

import argparse
import glob

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import lib_ge as ge
from lib_io import RES, SEED

OUT = RES / "split_half"
OUT.mkdir(parents=True, exist_ok=True)
C = np.array([1., -1., -1., 1.])


def run(split):
    d = pd.read_csv(RES / "stage1" / "siraj_anchored.tsv.gz", sep="\t", low_memory=False)
    rh = np.load(RES / "stage1" / "replicate_halves.npz")
    pos = pd.Series(np.arange(len(rh["keys"])), index=rh["keys"]).loc[d["unit_id"]].to_numpy()
    A, Bh = rh["A"][split][:, pos].T, rh["B"][split][:, pos].T
    covh = rh["cov_full"][pos] / rh["f_half"][pos][:, None, None]
    ok = np.isfinite(A).all(1) & np.isfinite(Bh).all(1)
    folds = d["outer_fold"].to_numpy()
    rows = []
    for direction, Yf, Yo in [("A->B", A, Bh), ("B->A", Bh, A)]:
        for link in ["linear", "sigmoid", "ispline"]:
            for f in range(5):
                tr, te = ok & (folds != f), ok & (folds == f)
                W = ge.whitening(covh[tr], tr.sum())
                if link == "ispline":
                    fit = ge.fit_link("ispline", Yf[tr], W, lam=1e-2, n_knots=5, n_restarts=1, seed=SEED + f)
                else:
                    fit = ge.fit_link(link, Yf[tr], W, n_restarts=4 if link == "sigmoid" else 1, seed=SEED + f)
                h = ge.heldout(fit["link"], Yf[te])
                o = pd.DataFrame({"unit_id": d.loc[te, "unit_id"].to_numpy(), "cell_type": d.loc[te, "cell_type"].to_numpy(),
                                  "locus_id": d.loc[te, "locus_id"].to_numpy(), "split": split, "direction": direction, "link": link,
                                  "fold": f, "yhat11": h["yhat11_global"], "yadd_fit": h["yhat11_add"], "eps_global_fit": h["eps_global"],
                                  "eps_raw_fit": h["eps_raw"], "y11_other": Yo[te, 3], "eps_raw_other": Yo[te] @ C,
                                  "n_clipped": h["n_clipped"]})
                rows.append(o)
            print(f"split{split} {direction} {link} done", flush=True)
    pd.concat(rows).to_csv(OUT / f"split{split}.tsv.gz", sep="\t", index=False)


def combine():
    u = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(str(OUT / "split*.tsv.gz")))], ignore_index=True)
    res = []
    for (s, dr, link), g in u.groupby(["split", "direction", "link"]):
        mse_add = np.mean((g["y11_other"] - g["yadd_fit"]) ** 2)
        mse_g = np.mean((g["y11_other"] - g["yhat11"]) ** 2)
        eo, eg = g["eps_raw_other"], g["eps_global_fit"]
        r = {"split": s, "direction": dr, "link": link, "n": len(g), "mse_add": mse_add, "mse_global": mse_g,
             "improvement": 1 - mse_g / mse_add,
             "pearson_epsglobal_fit_vs_epsraw_other": np.corrcoef(eg, eo)[0, 1] if eg.std() > 0 else np.nan,
             "spearman_epsglobal_fit_vs_epsraw_other": spearmanr(eg, eo)[0] if eg.std() > 0 else np.nan,
             "pearson_epsraw_fit_vs_epsraw_other": np.corrcoef(g["eps_raw_fit"], eo)[0, 1],
             "frac_units_clipped": float((g["n_clipped"] > 0).mean())}
        for ct, gc in g.groupby("cell_type"):
            r[f"improvement_{ct}"] = 1 - np.mean((gc["y11_other"] - gc["yhat11"]) ** 2) / np.mean((gc["y11_other"] - gc["yadd_fit"]) ** 2)
        res.append(r)
    r = pd.DataFrame(res)
    r.to_csv(OUT / "split_half_by_split.tsv", sep="\t", index=False)
    agg = r.drop(columns=["direction"]).groupby("link").agg(["mean", "min", "max"]).drop(columns=["split"], level=0)
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.reset_index().to_csv(OUT / "split_half_summary.tsv", sep="\t", index=False)
    print(r.groupby("link")[["improvement", "pearson_epsglobal_fit_vs_epsraw_other", "pearson_epsraw_fit_vs_epsraw_other",
                             "frac_units_clipped"]].agg(["mean", "min", "max"]).round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int)
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    combine() if a.combine else run(a.split)
