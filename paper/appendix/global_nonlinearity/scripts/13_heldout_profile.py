#!/usr/bin/env python3
"""Noise-robust held-out criterion (added after the simulations showed that the inversion-based predictor
g(g^-1 y10 + g^-1 y01 - g^-1 y00) amplifies noise near asymptotes and can fail to detect a TRUE global nonlinearity).

For every outer fold and fitted link (parameters saved by 04_fit_cv.py; nothing is refitted), each held-out unit's additive
latent effects (c,a,b) are fitted to all four haplotypes by GLS with g frozen (noise model of the table, also for links that were
trained unweighted). Outputs per unit: prof_loss (frozen g), prof_loss_lin (additive), eps_global_prof (= contrast of the fitted
g(z): the interaction implied by g at the unit's fitted location) and eps_residual_prof = eps_raw - eps_global_prof.
Usage: 13_heldout_profile.py --task i  (i indexes tables x weightings) ; output results/cv_profile/<table>_<weighting>.tsv.gz
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd

import lib_ge as ge
from lib_io import RES

TABLES = ["siraj_anchored", "siraj_log2fc", "abell_anchored", "abell_anchored_sumcoded"]
WEIGHTINGS = ["gls", "unweighted"]
OUT = RES / "cv_profile"
OUT.mkdir(parents=True, exist_ok=True)


def run(table, weighting):
    d = pd.read_csv(RES / "stage1" / f"{table}.tsv.gz", sep="\t", low_memory=False)
    cov = np.load(RES / "stage1" / f"noise_{table}.npz")["cov"]
    Y = d[["y00", "y10", "y01", "y11"]].to_numpy()
    rows = []
    for f in range(5):
        diag = json.load(open(RES / "cv" / table / weighting / f"fold{f}.json"))
        test = (d["outer_fold"] == f).to_numpy()
        lin_cache = {}
        for fit in diag["fits"]:
            ct = None if fit["cell"] == "all" else fit["cell"]
            te = test & (np.ones(len(d), bool) if ct is None else (d["cell_type"] == ct).to_numpy())
            W = ge.whitening(cov[te], te.sum())
            key = fit["scope"] + str(ct)
            if key not in lin_cache:
                lin_cache[key] = ge.heldout_profile(ge.LinearLink(), Y[te], W)["loss"]
            lk = ge.link_from_params(fit["link"], fit["params"])
            hp = ge.heldout_profile(lk, Y[te], W)
            o = pd.DataFrame({"unit_id": d.loc[te, "unit_id"].to_numpy(), "table": table, "weighting": weighting, "scope": fit["scope"],
                              "link": fit["link"], "fold": f, "prof_loss": hp["loss"], "prof_loss_lin": lin_cache[key],
                              "eps_global_prof": hp["eps_global_prof"]})
            o["eps_residual_prof"] = Y[te] @ ge.CONTRAST - o["eps_global_prof"].to_numpy()
            rows.append(o)
            print(f"{table} {weighting} fold{f} {fit['scope']}/{fit['cell']} {fit['link']}: held-out profile improvement "
                  f"{1 - hp['loss'].sum() / lin_cache[key].sum():.4f} (inner unconverged {hp['inner_unconverged']})", flush=True)
    pd.concat(rows).to_csv(OUT / f"{table}_{weighting}.tsv.gz", sep="\t", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    t, w = list(itertools.product(TABLES, WEIGHTINGS))[a.task]
    run(t, w)
