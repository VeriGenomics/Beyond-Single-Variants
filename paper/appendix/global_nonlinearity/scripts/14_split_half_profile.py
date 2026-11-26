#!/usr/bin/env python3
"""Independent-noise test of the profile (frozen-g) decomposition on count-level replicate halves (added with the
13_heldout_profile.py criterion).

For replicate split s and direction F->O (F = fit half, O = other half), outer 5-fold locus CV as in 10_split_half.py:
  g is fitted on the training units' F-half activities (GLS, half-data covariance);
  for held-out units, (c,a,b) are fitted to all four F-half haplotypes with g frozen -> eps_global_prof_F (interaction implied by g);
  target: eps_raw_O, the interaction measured in the independent O half.
Under "no global nonlinearity" eps_global_prof_F is pure F-noise, independent of eps_raw_O, so
  improvement_indep = 1 - mean((eps_O - eps_global_prof_F)^2) / mean(eps_O^2)  is <= 0 in expectation and
  corr(eps_global_prof_F, eps_O) is 0 in expectation. A positive value is evidence that g predicts measured epistasis in
  independent data. Links: sigmoid (shared, 4 restarts) and ispline (5 knots, lambda 1e-2), as in 10_split_half.py.
Reproducible-share decomposition (combine): with F/O noise independent, cov(eps_F, eps_O) estimates the variance of the
reproducible interaction; cov(eps_global_F, eps_O) / cov(eps_F, eps_O) = share of it aligned with g, and
cov(eps_F - eps_global_F, eps_O) / cov(eps_F, eps_O) = share remaining after removing the global component. Two versions:
  * profile (this script): eps_global_F from the frozen-g refit, which lets g absorb part of the unit's own eps -> UPPER bound
    on the g share;
  * inversion (10_split_half.py outputs): eps_global_F = g(g^-1 y10 + g^-1 y01 - g^-1 y00) - (y10 + y01 - y00), no
    absorption but noise-amplifying -> LOWER-bound-type estimate.
Strata are defined on the FIT half only (|z_F|, y00_F quintile within cell type) so selection is independent of O-half noise.
95% CIs: locus bootstrap (loci resampled with all their units, splits and directions).
Usage: 14_split_half_profile.py --task i  (i -> split x direction x link, 40 tasks) ; 14_split_half_profile.py --combine
"""
from __future__ import annotations

import argparse
import glob

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import lib_ge as ge
from lib_io import RES, SEED

OUT = RES / "split_half_profile"
OUT.mkdir(parents=True, exist_ok=True)
C = np.array([1., -1., -1., 1.])


DIRS = ["A->B", "B->A"]
LINKS = ["sigmoid", "ispline"]


def load_halves():
    d = pd.read_csv(RES / "stage1" / "siraj_anchored.tsv.gz", sep="\t", low_memory=False)
    rh = np.load(RES / "stage1" / "replicate_halves.npz")
    pos = pd.Series(np.arange(len(rh["keys"])), index=rh["keys"]).loc[d["unit_id"]].to_numpy()
    covh = rh["cov_full"][pos] / rh["f_half"][pos][:, None, None]
    return d, rh, pos, covh


def run(task):
    split, rest = divmod(task, len(DIRS) * len(LINKS))
    direction, link = DIRS[rest // len(LINKS)], LINKS[rest % len(LINKS)]
    d, rh, pos, covh = load_halves()
    A, Bh = rh["A"][split][:, pos].T, rh["B"][split][:, pos].T
    Yf, Yo = (A, Bh) if direction == "A->B" else (Bh, A)
    ok = np.isfinite(A).all(1) & np.isfinite(Bh).all(1)
    folds = d["outer_fold"].to_numpy()
    rows = []
    for f in range(5):
        tr, te = ok & (folds != f), ok & (folds == f)
        W = ge.whitening(covh[tr], tr.sum())
        if link == "ispline":
            fit = ge.fit_link("ispline", Yf[tr], W, lam=1e-2, n_knots=5, n_restarts=1, seed=SEED + f)
        else:
            fit = ge.fit_link(link, Yf[tr], W, n_restarts=2, seed=SEED + f)
        Wte = ge.whitening(covh[te], te.sum())
        hp = ge.heldout_profile(fit["link"], Yf[te], Wte)
        hl = ge.heldout_profile(ge.LinearLink(), Yf[te], Wte)
        o = pd.DataFrame({"unit_id": d.loc[te, "unit_id"].to_numpy(), "cell_type": d.loc[te, "cell_type"].to_numpy(),
                          "locus_id": d.loc[te, "locus_id"].to_numpy(), "split": split, "direction": direction, "link": link, "fold": f,
                          "eps_global_prof_fit": hp["eps_global_prof"], "eps_raw_fit": Yf[te] @ C, "eps_raw_other": Yo[te] @ C,
                          "prof_loss_fit": hp["loss"], "prof_loss_lin_fit": hl["loss"]})
        rows.append(o)
        print(f"split{split} {direction} {link} fold{f}: converged={fit.get('converged')} sec={fit.get('seconds', float('nan')):.0f} "
              f"corr(eps_global_prof_F, eps_O)={np.corrcoef(o.eps_global_prof_fit, o.eps_raw_other)[0, 1]:.4f}", flush=True)
    pd.concat(rows).to_csv(OUT / f"split{split}_{direction.replace('->', '')}_{link}.tsv.gz", sep="\t", index=False)


def _strata(u):
    q = u.groupby(["cell_type", "split", "direction"])["y00_fit"].transform(lambda x: pd.qcut(x, 5, labels=False, duplicates="drop"))
    out = {"all units": np.ones(len(u), bool),
           "|z_F| > 1.96": (u["z_fit"].abs() > 1.96).to_numpy(),
           "|z_F| > 1.96 and |eps_F| > 0.25": ((u["z_fit"].abs() > 1.96) & (u["eps_raw_fit"].abs() > 0.25)).to_numpy(),
           "|z_F| <= 1.96": (u["z_fit"].abs() <= 1.96).to_numpy()}
    for k in range(5):
        out[f"y00_F quintile {k + 1}"] = (q == k).to_numpy()
    return out


def _shares(u, rng, nb=1000):
    loci, inv = np.unique(u["locus_id"].to_numpy(), return_inverse=True)
    eF, eG, eO = u["eps_raw_fit"].to_numpy(), u["eps_g"].to_numpy(), u["eps_raw_other"].to_numpy()
    cols = [np.ones_like(eF), eF, eG, eO, eF * eO, eG * eO, eF * eF, eG * eG, eO * eO]
    S = np.stack([np.bincount(inv, c, len(loci)) for c in cols], 1)

    def stat(s):
        n, sF, sG, sO, sFO, sGO, sFF, sGG, sOO = s
        cFO, cGO = sFO / n - sF * sO / n ** 2, sGO / n - sG * sO / n ** 2
        vF, vG, vO = sFF / n - (sF / n) ** 2, sGG / n - (sG / n) ** 2, sOO / n - (sO / n) ** 2
        return np.array([cFO, cGO / cFO, 1 - cGO / cFO, cFO / np.sqrt(vF * vO), cGO / np.sqrt(vG * vO) if vG > 0 else np.nan])
    est = stat(S.sum(0))
    bs = np.array([stat(np.bincount(rng.integers(0, len(loci), len(loci)), minlength=len(loci)) @ S) for _ in range(nb)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    names = ["cov_epsF_epsO", "share_g", "share_residual", "corr_epsF_epsO", "corr_epsgF_epsO"]
    r = dict(zip(names, est))
    r |= {f"{k}_lo": v for k, v in zip(names, lo)} | {f"{k}_hi": v for k, v in zip(names, hi)}
    return r


def combine():
    d, rh, pos, covh = load_halves()
    se = pd.Series(np.sqrt(np.einsum("i,kij,j->k", C, covh, C)), index=d["unit_id"])
    prof = [pd.read_csv(f, sep="\t") for f in sorted(glob.glob(str(OUT / "split*_*_*.tsv.gz")))]
    inv = [pd.read_csv(f, sep="\t") for f in sorted(glob.glob(str(RES / "split_half" / "split*.tsv.gz")))]
    parts = []
    if prof:
        p_ = pd.concat(prof, ignore_index=True)
        parts.append(p_.assign(method="profile (frozen-g refit; upper bound)", eps_g=p_["eps_global_prof_fit"]))
    if inv:
        i_ = pd.concat(inv, ignore_index=True)
        i_ = i_[i_["link"] != "linear"]
        parts.append(i_.assign(method="inversion (lower-bound type)", eps_g=i_["eps_global_fit"]))
    u = pd.concat(parts, ignore_index=True)
    # fit-half REF activity and z from the half data
    y00 = np.full(len(u), np.nan)
    for (s, dr), idx in u.groupby(["split", "direction"]).groups.items():
        half = rh["A"][s] if dr == "A->B" else rh["B"][s]
        col = pd.Series(np.arange(len(rh["keys"])), index=rh["keys"]).loc[u.loc[idx, "unit_id"]].to_numpy()
        y00[np.asarray(idx)] = half[0, col]          # u has a RangeIndex, so labels are positions
    u["y00_fit"] = y00
    u["z_fit"] = u["eps_raw_fit"] / se.loc[u["unit_id"]].to_numpy()
    rng = np.random.default_rng(SEED)
    res = []
    for (method, link), g in u.groupby(["method", "link"]):
        g = g.reset_index(drop=True)
        for name, m in _strata(g).items():
            gm = g[m]
            if len(gm) < 50:
                continue
            res.append({"method": method, "link": link, "stratum": name, "n_unit_splits": len(gm), "n_splits": gm["split"].nunique(),
                        "n_loci": gm["locus_id"].nunique()} | _shares(gm, rng))
        print(f"{method} {link}: done", flush=True)
    r = pd.DataFrame(res)
    r.to_csv(OUT / "reproducible_share.tsv", sep="\t", index=False)
    print(r[["method", "link", "stratum", "n_unit_splits", "corr_epsF_epsO", "share_g", "share_g_lo", "share_g_hi", "share_residual",
             "corr_epsgF_epsO"]].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int)
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    combine() if a.combine else run(a.task)
