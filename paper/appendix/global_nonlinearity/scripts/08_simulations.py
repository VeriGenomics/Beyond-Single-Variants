#!/usr/bin/env python3
"""Stage 4: simulation sanity checks (fixed seeds). One call = one (scenario, replicate); --task indexes the grid.

All scenarios reuse the real Siraj anchored unit set: 9,978 units, their locus groups and outer folds, and their per-unit noise
covariance Sigma_i (03). Latent additive effects (c,a,b) are taken from the per-unit additive fit of the real data, rescaled onto
the latent scale of the true link so the simulated activities span the real activity range.
Scenarios
  null : g linear, no interaction                               -> how much 'improvement' does noise alone give?
  A_*  : pure global epistasis, sigmoid g with saturation strength weak/moderate/strong (upper asymptote closer to the data)
  B_*  : genuine latent interactions gamma on a fraction pi of units (+/- signs), g linear or moderate sigmoid
  C_*  : misspecification: true g = asymmetric Gompertz-type curve, or a linear link with a floor (softplus); fitted with sigmoid/spline
  D_*  : mixed-estimator anchoring: anchored y_h = r + d_h with r = y00 + e_r, e_r independent of / correlated with the skew noise,
         anchor SD inflated x1 / x3; compared with the pure four-haplotype estimator
Fitting = the main analysis (outer 5-fold locus-grouped CV, GLS weights from the noise model the analyst would use) with links
linear, sigmoid, ispline; the spline uses ONE fixed configuration (5 interior knots, lambda = 1e-2) instead of inner CV (cost).
Per unit: eps_raw, eps_global, eps_residual, eps_latent, true gamma, true reporter-scale global component (true g on true z),
and a measurement-only parametric-bootstrap SE of eps_residual (100 draws) for false-positive / power estimates.
Output: results/sims/<scenario>_rep<r>.tsv.gz + .json
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd

import lib_ge as ge
from lib_io import RES, SEED

OUT = RES / "sims"
OUT.mkdir(parents=True, exist_ok=True)
C = np.array([1., -1., -1., 1.])


class GompertzLink:   # asymmetric saturating link used only as a TRUE g (misspecification)
    kind = "gompertz"

    def __init__(self, L, U, k=1.0):
        self.L, self.U, self.k = L, U, k

    def g_np(self, z):
        return self.L + (self.U - self.L) * np.exp(-np.exp(-self.k * np.asarray(z, float)))


class SoftplusLink:   # floor effect: activity cannot go below L
    kind = "softplus"

    def __init__(self, L, s=1.0):
        self.L, self.s = L, s

    def g_np(self, z):
        return self.L + self.s * np.logaddexp(0, np.asarray(z, float) / self.s)


SCEN = {
    "null": dict(g="linear"),
    "A_weak": dict(g="sigmoid", sat=1.0), "A_moderate": dict(g="sigmoid", sat=0.35), "A_strong": dict(g="sigmoid", sat=0.1),
    "B_lin_pi05_g05": dict(g="linear", pi=0.05, gam=0.5), "B_lin_pi20_g05": dict(g="linear", pi=0.20, gam=0.5),
    "B_lin_pi05_g10": dict(g="linear", pi=0.05, gam=1.0),
    "B_sig_pi05_g05": dict(g="sigmoid", sat=0.35, pi=0.05, gam=0.5), "B_sig_pi20_g05": dict(g="sigmoid", sat=0.35, pi=0.20, gam=0.5),
    "B_sig_pi05_g10": dict(g="sigmoid", sat=0.35, pi=0.05, gam=1.0),
    "C_gompertz": dict(g="gompertz", sat=0.35, pi=0.05, gam=0.5), "C_floor": dict(g="softplus", pi=0.05, gam=0.5),
    "D_indep_x1": dict(g="sigmoid", sat=0.35, anchor="indep", anchor_k=1.0),
    "D_indep_x3": dict(g="sigmoid", sat=0.35, anchor="indep", anchor_k=3.0),
    "D_corr_x1": dict(g="sigmoid", sat=0.35, anchor="corr", anchor_k=1.0),
    "D_corr_x3": dict(g="sigmoid", sat=0.35, anchor="corr", anchor_k=3.0),
}
NREP = {"null": 10}
DEFAULT_NREP = 3
LINKS = ["linear", "sigmoid", "ispline"]


def grid():
    return [(s, r) for s in SCEN for r in range(NREP.get(s, DEFAULT_NREP))]


def true_link(spec, ylo, yhi):
    rng_y = yhi - ylo
    if spec["g"] == "linear":
        return ge.LinearLink()
    if spec["g"] == "sigmoid":       # data occupy [ylo, yhi]; asymptotes sat*range beyond (smaller = stronger saturation)
        return ge.SigmoidLink(ylo - spec["sat"] * rng_y, yhi + spec["sat"] * rng_y)
    if spec["g"] == "gompertz":
        return GompertzLink(ylo - spec["sat"] * rng_y, yhi + spec["sat"] * rng_y)
    return SoftplusLink(ylo + 0.15 * rng_y, 0.3)


def ginv_true(link, y):
    y = np.asarray(y, float)
    if link.kind == "sigmoid":
        return np.log((y - link.L) / (link.U - y))
    if link.kind == "gompertz":
        return -np.log(-np.log((y - link.L) / (link.U - link.L))) / link.k
    if link.kind == "softplus":
        return link.s * np.log(np.expm1((y - link.L) / link.s))
    return y


def to_latent(link, Yadd, ylo, yhi):
    """Affine map of the additive reporter-scale truth onto the latent scale such that the simulated activities span the
    observed activity range [ylo, yhi] (so 'sat' controls how close the data come to the asymptotes). Additivity is kept."""
    if link.kind == "linear":
        return Yadd
    lo, hi = np.quantile(Yadd, [0.002, 0.998])
    if link.kind == "softplus":     # data reach down onto the floor
        zl, zh = -1.0, float(ginv_true(link, yhi))
    else:
        zl, zh = float(ginv_true(link, ylo)), float(ginv_true(link, yhi))
    return zl + (Yadd - lo) / (hi - lo) * (zh - zl)


def run(scen, rep):
    spec = SCEN[scen]
    rng = np.random.default_rng(SEED + 7919 * rep + sum(map(ord, scen)))
    d = pd.read_csv(RES / "stage1" / "siraj_anchored.tsv.gz", sep="\t", low_memory=False)
    cov = np.load(RES / "stage1" / "noise_siraj_anchored.npz")["cov"]
    Yobs = d[["y00", "y10", "y01", "y11"]].to_numpy()
    lat = ge.fit_link("linear", Yobs, ge.whitening(cov, len(d)))["latent"]
    n = len(d)
    ylo, yhi = np.quantile(Yobs, [0.005, 0.995])
    g = true_link(spec, ylo, yhi)
    # true latent: additive part on latent scale; c from REF, a/b from the additive fit, all rescaled consistently
    Zadd = lat @ ge.MIX.numpy().T
    Z = to_latent(g, Zadd, ylo, yhi)
    sd_lat = float(np.std(Z[:, 1] - Z[:, 0]))
    gamma = np.zeros(n)
    if spec.get("pi"):
        k = rng.random(n) < spec["pi"]
        gamma[k] = spec["gam"] * sd_lat * rng.choice([-1, 1], k.sum()) * (0.5 + rng.random(k.sum()))
        Z[:, 3] = Z[:, 3] + gamma
    Ytrue = g.g_np(Z)
    Lc = np.linalg.cholesky(cov + 1e-10 * np.eye(4))
    noise = np.einsum("nij,nj->ni", Lc, rng.standard_normal((n, 4)))
    cov_fit = cov
    if spec.get("anchor"):
        # anchored estimator: r = y00 + e_r (anchor noise), d_h = (y_h - y00) + e_d. Skew noise from Sigma_i (relative part).
        sd00 = np.sqrt(cov[:, 0, 0])
        e_r = spec["anchor_k"] * sd00 * (rng.standard_normal(n) if spec["anchor"] == "indep" else 0.0)
        if spec["anchor"] == "corr":   # anchor shares the REF-oligo noise of the skews (as in the real assay), inflated
            e_r = spec["anchor_k"] * noise[:, 0]
        dnoise = noise[:, 1:] - noise[:, [0]]
        Y = np.column_stack([Ytrue[:, 0] + e_r, (Ytrue[:, 0] + e_r)[:, None] + (Ytrue[:, 1:] - Ytrue[:, [0]]) + dnoise])
        Ypure = Ytrue + noise
    else:
        Y = Ytrue + noise
        Ypure = None
    # true global component on the reporter scale (what a perfect correction would attribute to g)
    gtrue_comp = Ytrue[:, 1] + Ytrue[:, 2] - Ytrue[:, 0]
    true_global = g.g_np(Z[:, 1] + Z[:, 2] - Z[:, 0]) - gtrue_comp
    true_eps_reporter = Ytrue @ C
    folds = d["outer_fold"].to_numpy()
    rows, diag = [], {"scenario": scen, "rep": rep, "spec": spec, "true_link": getattr(g, "__dict__", {}), "fits": []}
    for rep_name, YY in [("main", Y)] + ([("pure", Ypure)] if Ypure is not None else []):
        for link in LINKS:
            o = {k: np.full(n, np.nan) for k in ["eps_global", "eps_residual", "eps_latent", "se_residual_meas", "n_clipped",
                                                 "prof_loss", "prof_loss_lin", "eps_global_prof"]}
            for f in range(5):
                tr, te = folds != f, folds == f
                W = ge.whitening(cov_fit[tr], tr.sum())
                if link == "ispline":
                    fit = ge.fit_link("ispline", YY[tr], W, lam=1e-2, n_knots=5, n_restarts=1, seed=SEED + f)
                else:
                    fit = ge.fit_link(link, YY[tr], W, n_restarts=4 if link == "sigmoid" else 1, seed=SEED + f)
                h = ge.heldout(fit["link"], YY[te])
                for k in ["eps_global", "eps_residual", "eps_latent", "n_clipped"]:
                    o[k][te] = h[k]
                Wte = ge.whitening(cov_fit[te], te.sum())
                hp = ge.heldout_profile(fit["link"], YY[te], Wte)
                o["prof_loss"][te] = hp["loss"]
                o["eps_global_prof"][te] = hp["eps_global_prof"]
                o["prof_loss_lin"][te] = ge.heldout_profile(ge.LinearLink(), YY[te], Wte)["loss"]
                # measurement-only parametric bootstrap SE of eps_residual (g fixed)
                Lte = Lc[te]
                draws = []
                for _ in range(100):
                    Yb = YY[te] + np.einsum("nij,nj->ni", Lte, rng.standard_normal((te.sum(), 4)))
                    draws.append(ge.heldout(fit["link"], Yb)["eps_residual"])
                o["se_residual_meas"][te] = np.std(draws, axis=0)
                diag["fits"].append({"rep": rep_name, "link": link, "fold": f, "params": fit["link"].params(),
                                     "converged": fit.get("converged"), "at_span_cap": fit.get("at_span_cap"), "seconds": fit.get("seconds")})
            df = pd.DataFrame(o)
            df["eps_raw"] = YY @ C
            df["link"], df["estimator"] = link, rep_name
            df["unit"] = np.arange(n)
            df["gamma"], df["true_global"], df["true_eps_reporter"] = gamma, true_global, true_eps_reporter
            df["locus_id"], df["cell_type"] = d["locus_id"].to_numpy(), d["cell_type"].to_numpy()
            df["se_eps_raw"] = np.sqrt(np.einsum("i,kij,j->k", C, cov, C))
            rows.append(df)
            print(f"{scen} rep{rep} {rep_name} {link}: improvement={1 - np.mean(df.eps_residual**2) / np.mean(df.eps_raw**2):.4f}", flush=True)
    pd.concat(rows).to_csv(OUT / f"{scen}_rep{rep}.tsv.gz", sep="\t", index=False)
    json.dump(diag, open(OUT / f"{scen}_rep{rep}.json", "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


def combine():
    rows = []
    for s, r in grid():
        f = OUT / f"{s}_rep{r}.tsv.gz"
        if not f.exists():
            print(f"missing {f.name}")
            continue
        u = pd.read_csv(f, sep="\t")
        for (est, link), g in u.groupby(["estimator", "link"]):
            null = g["gamma"] == 0
            z_res = g["eps_residual"] / g["se_residual_meas"].clip(lower=1e-9)
            z_raw = g["eps_raw"] / g["se_eps_raw"]
            rec = {"scenario": s, "rep": r, "estimator": est, "link": link, "n": len(g),
                   "improvement": 1 - np.mean(g["eps_residual"] ** 2) / np.mean(g["eps_raw"] ** 2),
                   "r2cv_eps": 1 - np.sum(g["eps_residual"] ** 2) / np.sum((g["eps_raw"] - g["eps_raw"].mean()) ** 2),
                   "fpr_residual": float((z_res[null].abs() > 1.96).mean()), "fpr_raw": float((z_raw[null].abs() > 1.96).mean()),
                   "mean_eps_latent_null": float(g.loc[null, "eps_latent"].mean()),
                   "mean_eps_residual_null": float(g.loc[null, "eps_residual"].mean()),
                   "mean_eps_raw_null": float(g.loc[null, "eps_raw"].mean()),
                   "frac_clipped": float((g["n_clipped"] > 0).mean()),
                   "improvement_profile": 1 - g["prof_loss"].sum() / g["prof_loss_lin"].sum(),
                   "r2_profile_decomp": 1 - np.sum((g["eps_raw"] - g["eps_global_prof"]) ** 2) / np.sum((g["eps_raw"] - g["eps_raw"].mean()) ** 2)}
            if g["true_global"].std() > 1e-9 and g["eps_global_prof"].std() > 0:
                rec["r_global_prof_vs_true"] = float(np.corrcoef(g["eps_global_prof"], g["true_global"])[0, 1])
            if g["true_global"].std() > 1e-9:
                rec["r_global_vs_true"] = float(np.corrcoef(g["eps_global"], g["true_global"])[0, 1])
                rec["bias_global"] = float((g["eps_global"] - g["true_global"]).mean())
                rec["rmse_global"] = float(np.sqrt(((g["eps_global"] - g["true_global"]) ** 2).mean()))
                rec["var_frac_raw_from_true_global"] = float(np.var(g["true_global"]) / np.var(g["eps_raw"]))
            if (~null).sum() > 5:
                rec["power_residual"] = float((z_res[~null].abs() > 1.96).mean())
                rec["power_raw"] = float((z_raw[~null].abs() > 1.96).mean())
                rec["r_latent_gamma"] = float(np.corrcoef(g["eps_latent"], g["gamma"])[0, 1])
                rec["r_residual_gamma"] = float(np.corrcoef(g["eps_residual"], g["gamma"])[0, 1])
                rec["r_raw_gamma"] = float(np.corrcoef(g["eps_raw"], g["gamma"])[0, 1])
                rec["sign_agree_residual"] = float((np.sign(g.loc[~null, "eps_residual"]) == np.sign(g.loc[~null, "gamma"])).mean())
                rec["sign_agree_latent"] = float((np.sign(g.loc[~null, "eps_latent"]) == np.sign(g.loc[~null, "gamma"])).mean())
            rows.append(rec)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "sim_summary.tsv", sep="\t", index=False)
    agg = t.drop(columns=["rep"]).groupby(["scenario", "estimator", "link"], sort=False).mean(numeric_only=True).reset_index()
    agg.to_csv(OUT / "sim_summary_mean.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(agg.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int)
    ap.add_argument("--scenario")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    if a.list:
        print(len(grid()))
        return
    if a.combine:
        combine()
        return
    s, r = grid()[a.task] if a.task is not None else (a.scenario, a.rep)
    run(s, r)


if __name__ == "__main__":
    main()
