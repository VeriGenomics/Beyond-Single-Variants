#!/usr/bin/env python3
"""Power check for the protocol's global-nonlinearity tests (Steps 2-5) on Siraj: would they detect a global readout
nonlinearity of the size the v1 analysis estimates?

Planted truth (same 8,311 canonical rows, same per-unit noise covariance Σ as run_steps.py):
  g     = v1 shared sigmoid, anchored, GLS (robust full-data refit, results/convergence_audit/fulldata_robust/, mean of the
          5 folds: L ~ -1.01, U ~ 8.67).
  Y_glb = g(c, c+a, c+b, c+a+b) with (c,a,b) fitted per unit to the OBSERVED data with g frozen (GLS, lib_ge _FixedProfile):
          a purely global truth whose interactions are exactly the v1 frozen-g ('refit') component, i.e. the v1 UPPER-bound size.
  Y_lin = GLS additive fit to the observed data (linear link): no interaction at all.
  Y_k   = Y_lin + k (Y_glb - Y_lin), k in {0, 0.5, 1, 2}; k = 1 is exactly a monotone global model, k = 0 is the additive null.
  data  = Y_k + one draw from N(0, Σ_unit)   (single noise, like the real data; NOT the protocol's double-noise null).
Statistics per replicate (protocol code, exactcov conventions): Step 4 ridge R² (pooled all / T2, per cell) and how much of
the planted interaction it recovers; Step 5 quad / sym held-out MSE reduction per cell type; Step 3 significant sign-flip %
(all / T2; validity: a monotone g must not raise it); Step 2 lowest/highest-decile mean eps (pooled + per cell).
--specific: adds realistic PAIR-SPECIFIC epistasis to every replicate (k = 0 included), so the simulated eps has the real data's
reliable variance: gamma = observed eps permuted across units within (cell type x T2) strata (T2 strata with < 10 units are
pooled with their cell type), scaled to the stratum's reliable variance var(eps) - mean(eps_se^2), added as (gamma/4)*C
(changes eps by gamma; leaves ybar and both main effects unchanged). Permutation removes any association with activity.
Without it, observed-vs-simulated comparisons are biased (real eps contains specific signal the simulations lack).
Power = fraction of k>0 replicates beyond the k=0 replicates' 95th percentile (one-sided, direction of the planted effect).
The observed real-data statistics are also referred to the k=0 distribution (a correctly single-noise null).
Usage: power_check.py --k K --nrep N --seed S [--specific]  ->  results/power/k{K}_s{S}[_spec].tsv
       power_check.py --combine [--specific]                 ->  results/power/{power_summary,power_any_cell,planted_and_recovered}[_spec].tsv
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
# Working directory for outputs: $PREDICTION_TABLES/global_nonlinearity/protocol_v2 (code stays in the repo).
WORK = Path(__import__("os").environ.get("PREDICTION_TABLES", str(Path(__import__("os").environ.get("PROJECT_ROOT", ".")) / "prediction_tables"))) / "global_nonlinearity" / "protocol_v2"
(WORK / "results").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
import run_steps as rs  # noqa: E402  (also puts the v1 scripts dir on sys.path)
import epistasis_correction as ec  # noqa: E402
import lib_ge as ge  # noqa: E402
from lib_io import RES  # noqa: E402

OUT = WORK / "results" / "power"
OUT.mkdir(parents=True, exist_ok=True)
C = rs.C
CELLS = ["A549", "HCT116", "HepG2", "K562", "SK-N-SH"]


def planted_g():
    ps = [json.load(open(RES / "convergence_audit" / "fulldata_robust" / f"fold{f}.json"))["refit"]["params"] for f in range(5)]
    return ge.SigmoidLink(np.mean([p["L"] for p in ps]), np.mean([p["U"] for p in ps]))


def truths(df, cov):
    Y = df[["y00", "y10", "y01", "y11"]].to_numpy()
    W = ge.whitening(cov, len(df))
    A = torch.einsum("nij,jk->nik", W, ge.MIX)
    bw = torch.einsum("nij,nj->ni", W, torch.tensor(Y))
    sol = torch.linalg.lstsq(A, bw.unsqueeze(-1)).solution.squeeze(-1)
    Y_lin = (sol @ ge.MIX.T).numpy()
    g = planted_g()
    fp = ge._FixedProfile(g, Y, W)
    lat = fp.inner(torch.zeros(1))
    with torch.no_grad():
        Y_glb = fp.g(lat @ ge.MIX.T, None).numpy()
    return Y_lin, Y_glb, g, int(fp.inner_unconverged)


def stats(d, cov, eps_true, rng_unused=None):
    """All statistics on one data set d (columns y00..y11, se.., cell_type, locus_id, is_T2)."""
    Y = d[["y00", "y10", "y01", "y11"]].to_numpy()
    out = {}
    d = ec.add_eps(d)
    d["eps_se"] = np.sqrt(np.einsum("i,kij,j->k", C, cov, C))       # exactcov convention
    r = ec.ridge_correct(d)
    for name, m in [("all", np.ones(len(r), bool)), ("T2", r.is_T2.to_numpy())]:
        out[f"ridge_r2_{name}"] = r2_score(r.eps[m], r.eps_global[m])
        if eps_true is not None:
            et = eps_true[m]
            out[f"ridge_recovered_{name}"] = 1 - np.mean((et - r.eps_global[m]) ** 2) / np.var(et)   # R² of planted eps by ridge
            out[f"planted_share_{name}"] = np.var(et) / np.var(r.eps[m])                              # planted var / total var(eps)
    for ct in CELLS:
        m = (r.cell_type == ct).to_numpy()
        out[f"ridge_r2_all_{ct}"] = r2_score(r.eps[m], r.eps_global[m])
    # Step 5 curvature (no inner null: the k=0 replicates are the null)
    for ct in CELLS:
        idx = np.flatnonzero((d.cell_type == ct).to_numpy())
        Yc = Y[idx]
        center = np.median(Yc)
        loci = d.locus_id.to_numpy()[idx]
        for fam in ("quad", "sym"):
            kmax = (0.49 if fam == "quad" else 0.95) / np.abs(Yc - center).max()
            k_hat, red = ec._fit_family(Yc - center, loci, fam, kmax, 5)
            out[f"curv_{fam}_{ct}"] = red
            out[f"curvk_{fam}_{ct}"] = k_hat
    # Step 3 significant sign flips
    flips = rs.sig_flips_cov(Y, cov)
    out["flip_pct_all"] = 100 * flips.mean()
    out["flip_pct_T2"] = 100 * flips[d.is_T2.to_numpy()].mean()
    # Step 2 decile means of eps by additive prediction
    for ct in ["pooled"] + CELLS:
        m = np.ones(len(d), bool) if ct == "pooled" else (d.cell_type == ct).to_numpy()
        add = Y[m, 1] + Y[m, 2] - Y[m, 0]
        b = pd.qcut(add, 10, labels=False, duplicates="drop")
        means = pd.Series(Y[m] @ C).groupby(b).mean()
        out[f"dec_low_{ct}"], out[f"dec_high_{ct}"] = means.iloc[0], means.iloc[-1]
    return out


def specific_gamma(df, eps_se, rng):
    eps = df.eps.to_numpy()
    g = np.zeros(len(df))
    for ct, sub in df.groupby("cell_type"):
        idx_ct = sub.index.to_numpy()
        t2 = sub.is_T2.to_numpy()
        groups = [idx_ct[t2], idx_ct[~t2]] if t2.sum() >= 10 else [idx_ct]
        for ix in groups:
            tau2 = max(np.var(eps[ix]) - np.mean(eps_se[ix] ** 2), 0.0)
            g[ix] = rng.permutation(eps[ix]) * np.sqrt(tau2 / np.var(eps[ix]))
    return g


def task(k, nrep, seed, specific=False):
    t0 = time.time()
    df, cov = rs.load("siraj")
    assert sorted(df.cell_type.unique()) == CELLS
    Y_lin, Y_glb, g, n_unconv = truths(df, cov)
    Ytrue = Y_lin + k * (Y_glb - Y_lin)
    eps_true = Ytrue @ C
    L = np.linalg.cholesky(cov)
    rng = np.random.default_rng(seed)
    rows = []
    eps_se = np.sqrt(np.einsum("i,kij,j->k", C, cov, C))
    df_eps = ec.add_eps(df)
    if k == 0 and seed == 0 and not specific:   # observed data, once
        rows.append({"k": "observed", "rep": -1, **stats(df.copy(), cov, None)})
        print(f"observed done ({time.time() - t0:.0f}s)", flush=True)
    for rep in range(nrep):
        d = df.copy()
        Yr = Ytrue + rs.draw(L, rng)
        if specific:
            Yr = Yr + (specific_gamma(df_eps, eps_se, rng)[:, None] / 4) * C
        d[["y00", "y10", "y01", "y11"]] = Yr
        rows.append({"k": k, "rep": rep, **stats(d, cov, eps_true)})
        if rep % 10 == 0:
            print(f"k={k} rep {rep} ({time.time() - t0:.0f}s)", flush=True)
    t = pd.DataFrame(rows)
    t["g_L"], t["g_U"], t["inner_unconverged_units"] = g.L, g.U, n_unconv
    t.to_csv(OUT / f"k{k}_s{seed}{'_spec' if specific else ''}.tsv", sep="\t", index=False)
    print(f"done {len(t)} rows in {time.time() - t0:.0f}s; planted g L={g.L:.3f} U={g.U:.3f}; inner unconverged {n_unconv}")


# direction of the planted effect for each statistic family (from the k=2 mean vs k=0 mean, decided in combine and printed)
def combine(specific=False):
    sfx = "_spec" if specific else ""
    files = sorted(glob.glob(str(OUT / f"k*_s[0-9]{sfx}.tsv")))
    t = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
    obs = pd.read_csv(OUT / "k0_s0.tsv", sep="\t")
    obs = obs[obs.k == "observed"].iloc[0]
    t = t[t.k != "observed"]
    sims = t[t.k != "observed"].copy()
    sims["k"] = sims.k.astype(float)
    null = sims[sims.k == 0]
    stat_cols = [c for c in t.columns if c.split("_")[0] in ("ridge", "curv", "flip", "dec") and not c.startswith("ridge_recovered")]
    rows = []
    for c in stat_cols:
        nm, n2 = null[c].mean(), sims[sims.k == 2][c].mean()
        up = n2 >= nm                                     # planted effect pushes the statistic up (or down)
        thr = null[c].quantile(0.95 if up else 0.05)
        r = {"stat": c, "direction": "up" if up else "down", "null_mean": nm, "null_thr95": thr,
             "observed": obs[c],
             "observed_p_vs_k0": ((1 + ((null[c] >= obs[c]) if up else (null[c] <= obs[c])).sum()) / (1 + len(null)))}
        for k in sorted(sims.k.unique()):
            x = sims[sims.k == k][c]
            r[f"mean_k{k:g}"] = x.mean()
            r[f"power_k{k:g}"] = ((x > thr) if up else (x < thr)).mean()
        rows.append(r)
    s = pd.DataFrame(rows)
    rec = sims.groupby("k")[["ridge_recovered_all", "ridge_recovered_T2", "planted_share_all", "planted_share_T2"]].mean()
    # "any cell" power for per-cell tests at a Bonferroni-style per-cell threshold (null 99th percentile)
    anyc = []
    for fam in ["curv_quad", "curv_sym", "ridge_r2_all"]:
        cols = [f"{fam}_{ct}" for ct in CELLS]
        thr = {c: null[c].quantile(0.99) for c in cols}
        for k in sorted(sims.k.unique()):
            x = sims[sims.k == k]
            anyc.append({"test": fam, "k": k, "power_any_cell_at_null99": np.mean(np.any([x[c] > thr[c] for c in cols], axis=0)),
                         "observed_any_cell_exceeds_null99": bool(any(obs[c] > thr[c] for c in cols))})
    anyc = pd.DataFrame(anyc)
    s.to_csv(OUT / f"power_summary{sfx}.tsv", sep="\t", index=False)
    rec.to_csv(OUT / f"planted_and_recovered{sfx}.tsv", sep="\t")
    anyc.to_csv(OUT / f"power_any_cell{sfx}.tsv", sep="\t", index=False)
    n_by_k = sims.groupby("k").size().to_dict()
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        print("replicates per k:", n_by_k)
        print(rec.round(4).to_string())
        print(s.round(4).to_string(index=False))
        print(anyc.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float)
    ap.add_argument("--nrep", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--specific", action="store_true")
    a = ap.parse_args()
    if a.combine:
        combine(a.specific)
    else:
        task(a.k if a.k != int(a.k) else int(a.k), a.nrep, a.seed, a.specific)
