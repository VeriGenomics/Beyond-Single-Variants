#!/usr/bin/env python3
"""Full-data (main-analysis) fits with the robust inner solve of 17_robust_inner_refit.py, and the downstream decomposition,
significance labels and T2/T3 recomputed from them. Primary model only: siraj_anchored, GLS, shared sigmoid, 5 outer folds.

Per fold (--fold k):
  * robust profile at the original CV optimum (results/cv/siraj_anchored/gls/fold{k}.json): loss, envelope gradient,
    number of units whose best inner basin differs from the original initialisation;
  * robust refit of g: L-BFGS-B from the original optimum and from the 4 deterministic margin inits of fit_link; ge.fit_link's
    `converged` formula unchanged; ring scan certificate; Hessian SE of (L, U);
  * held-out profile decomposition with the robust inner (refitted g; also original g);
  * measurement SE of the profile residual: 07's parametric bootstrap (same seed and draws, 300) through the robust held-out
    solve. g-uncertainty: 07's sd_residual_prof_g is reused (median 0.4% of the measurement SE; 20 robust refits per fold
    would cost ~days) -- documented.
--combine:
  * decomposition metrics (as 05): profile improvement vs additive (locus bootstrap CI), r2 of eps explained by eps_global_prof,
    sum res^2 / sum raw^2, |z| > 2 fractions, T2 mean |eps| and sign concordance -- original vs robust;
  * 07's combine() on the robust unit table (matched Siraj-like rule) -> labels/summary in a shadow results tree;
  * 09's t2()/t3() with RES pointed at the shadow tree, whose cv_eval/oof_units.tsv.gz has the robust eps_global_prof /
    eps_residual_prof for the primary model (all other rows unchanged) and whose significance/ holds only the robust labels.
Nothing under results/ outside results/convergence_audit/fulldata_robust/ is written.
Usage: 18_fulldata_robust.py --fold k ; 18_fulldata_robust.py --combine
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

import lib_ge as ge
from lib_io import RES, SEED

m15 = importlib.import_module("15_convergence_audit")
m17 = importlib.import_module("17_robust_inner_refit")
OUT = m15.OUT / "fulldata_robust"
OUT.mkdir(parents=True, exist_ok=True)
SHADOW = OUT / "shadow_results"
C, MIX = m15.C, ge.MIX
TABLE, SCOPE, LINK = "siraj_anchored", "shared", "sigmoid"
B_MEAS = 300


def run(fold):
    t_start = time.time()
    d = pd.read_csv(RES / "stage1" / f"{TABLE}.tsv.gz", sep="\t", low_memory=False)
    cov = np.load(RES / "stage1" / f"noise_{TABLE}.npz")["cov"]
    Y = d[["y00", "y10", "y01", "y11"]].to_numpy()
    te = (d["outer_fold"] == fold).to_numpy()
    tr = ~te
    W, W_te = ge.whitening(cov[tr], tr.sum()), ge.whitening(cov[te], te.sum())
    n = int(tr.sum())
    diag = json.load(open(RES / "cv" / TABLE / "gls" / f"fold{fold}.json"))
    fr = [f for f in diag["fits"] if f["scope"] == SCOPE and f["cell"] == "all" and f["link"] == LINK][0]
    lk0 = ge.link_from_params(LINK, fr["params"])
    st = m15.setup(LINK, Y[tr], 0.0, 4)
    x0 = m15.phi_of(LINK, lk0, st)
    rep = {"fold": fold, "n_train": n, "n_test": int(te.sum()), "original": {"params": fr["params"], "loss": fr["loss"],
           "converged": fr["converged"], "max_abs_proj_grad": fr.get("max_abs_proj_grad"), "inner_unconverged_units": fr.get("inner_unconverged_units")}}

    def prof_new():
        return m17.RobustProfile(LINK, Y[tr], W, 0.0, link0=None, cap=st["cap"])

    p0 = prof_new()
    f0, g0 = p0.fun_grad(x0)
    rep["at_original"] = {"loss_robust": f0, "grad_max": float(np.abs(g0).max()), "inner_unconverged": p0.inner_unconverged,
                          "n_basin_switched": p0.n_basin_switched, "n_fallback": p0.n_fallback, "n_fallback_improved": p0.n_fallback_improved}
    print(f"[0] fold{fold}: original loss {fr['loss']:.4f} -> robust inner {f0:.4f}; |grad| {np.abs(g0).max():.3g}; "
          f"basin-switched units {p0.n_basin_switched}; inner_unconv {p0.inner_unconverged}", flush=True)

    runs = []
    for label, start in [("from original optimum", x0)] + [(f"margin init {k}", s) for k, s in enumerate(st["inits"])]:
        p = prof_new()
        t0 = time.time()
        res = minimize(p.fun_grad, start, jac=True, method="L-BFGS-B", bounds=st["bounds"],
                       options={"maxiter": 3000, "ftol": 1e-12, "gtol": 1e-7, "maxls": 50})
        tot, grad = p.fun_grad(res.x)
        runs.append({"label": label, "x": res.x.tolist(), "loss": tot, "grad": grad.tolist(), "success": bool(res.success),
                     "message": str(res.message), "nfev": int(res.nfev), "inner_unconverged": p.inner_unconverged,
                     "n_basin_switched": p.n_basin_switched, "seconds": time.time() - t0})
        print(f"[1] {label}: loss={tot:.6f} success={res.success} |grad|={np.abs(grad).max():.3g} nfev={res.nfev} "
              f"inner_unconv={p.inner_unconverged} sec={time.time() - t0:.0f}", flush=True)
    best = min(runs, key=lambda r: r["loss"])
    xb = np.array(best["x"])
    crit = m15.criterion(LINK, xb, np.array(best["grad"]), best["loss"], n, best["inner_unconverged"], best["success"], st["bounds"])
    pb = prof_new()
    lk1 = pb.link_np(torch.tensor(xb))
    f = lambda x: pb.fun_grad(np.asarray(x, float))[0]
    fb = f(xb)
    ang = np.linspace(0, 2 * np.pi, 17)[:-1]
    dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
    ring = []
    for r in [1e-5, 1e-4, 1e-3]:
        vals = np.array([f(xb + r * dv) - fb for dv in dirs])
        ring.append({"radius": r, "min_delta_f": float(vals.min()), "n_decrease": int((vals < -1e-9).sum()), "n_dirs": len(dirs)})
    h = 5e-3
    H = np.zeros((2, 2))
    E = np.eye(2) * h
    for a in range(2):
        H[a, a] = (f(xb + E[a]) - 2 * fb + f(xb - E[a])) / h ** 2
    H[0, 1] = H[1, 0] = (f(xb + E[0] + E[1]) - f(xb + E[0] - E[1]) - f(xb - E[0] + E[1]) + f(xb - E[0] - E[1])) / (4 * h * h)

    def LU(x):
        Lt, Ut = ge._sig_forward(torch.tensor(x), st["cap"])
        return np.array([float(Lt), float(Ut)])
    Jm = np.stack([(LU(xb + e) - LU(xb - e)) / 2e-6 for e in np.eye(2) * 1e-6], 1)
    se = np.sqrt(np.clip(np.diag(Jm @ (2 * np.linalg.inv(H)) @ Jm.T), 0, None))
    rep["refit"] = {"runs": runs, "best_label": best["label"], "loss": best["loss"], "params": lk1.params(), "criterion": crit, "ring": ring,
                    "se_L": float(se[0]), "se_U": float(se[1]), "dL_over_se": float((lk1.L - lk0.L) / se[0]),
                    "dU_over_se": float((lk1.U - lk0.U) / se[1]), "delta_loss_vs_original_x_robust": best["loss"] - f0}
    print(f"[2] best {best['label']} loss {best['loss']:.4f} (orig x robust {f0:.4f}); L,U {lk0.L:.4f},{lk0.U:.4f} -> {lk1.L:.4f},{lk1.U:.4f} "
          f"(SE {se[0]:.4f},{se[1]:.4f}); criterion {json.dumps(crit)}; ring {json.dumps(ring)}", flush=True)

    # held-out decomposition
    h_def = ge.heldout_profile(lk0, Y[te], W_te)
    h_orig = m17.heldout_profile_robust(lk0, Y[te], W_te)
    h_new = m17.heldout_profile_robust(lk1, Y[te], W_te)
    hl = ge.heldout_profile(ge.LinearLink(), Y[te], W_te)
    # parametric bootstrap, same rng stream as 07 (first B_MEAS draws of default_rng(SEED + 31*fold))
    rng = np.random.default_rng(SEED + 31 * fold)
    Lc = np.linalg.cholesky(cov[te] + 1e-10 * np.eye(4))
    ep = []
    for b in range(B_MEAS):
        Yb = Y[te] + np.einsum("nij,nj->ni", Lc, rng.standard_normal((te.sum(), 4)))
        ep.append(Yb @ C - m17.heldout_profile_robust(lk1, Yb, W_te)["eps_global_prof"])
        if b % 50 == 0:
            print(f"[3] bootstrap {b}/{B_MEAS} t={time.time() - t_start:.0f}s", flush=True)
    ep = np.array(ep)
    o = pd.DataFrame({"unit_id": d.loc[te, "unit_id"].to_numpy(), "fold": fold, "eps_raw": Y[te] @ C,
                      "eps_global_prof_default": h_def["eps_global_prof"], "eps_global_prof_robust_orig_g": h_orig["eps_global_prof"],
                      "eps_global_prof_robust": h_new["eps_global_prof"], "prof_loss_default": h_def["loss"],
                      "prof_loss_robust_orig_g": h_orig["loss"], "prof_loss_robust": h_new["loss"], "prof_loss_lin": hl["loss"],
                      "se_residual_prof_meas_robust": ep.std(0), "basin_new_g": h_new["basin"]})
    rep["heldout"] = {"inner_unconverged_robust": h_new["inner_unconverged"], "basin_switched_robust": h_new["n_basin_switched"],
                      "rms_eps_diff_robust_vs_default": float(np.sqrt(((o.eps_global_prof_robust - o.eps_global_prof_default) ** 2).mean())),
                      "n_abs_diff_gt_0.01": int(((o.eps_global_prof_robust - o.eps_global_prof_default).abs() > 0.01).sum()),
                      "corr_robust_vs_default": float(np.corrcoef(o.eps_global_prof_robust, o.eps_global_prof_default)[0, 1])}
    rep["seconds"] = time.time() - t_start
    print(f"[4] {json.dumps(rep['heldout'])}", flush=True)
    o.to_csv(OUT / f"units_fold{fold}.tsv.gz", sep="\t", index=False)
    json.dump(m15.jsonable(rep), open(OUT / f"fold{fold}.json", "w"), indent=1, default=str)
    print(f"done fold{fold} in {time.time() - t_start:.0f}s", flush=True)


def _boot_ratio(g, num, den, rng, nb=1000):
    loci, inv = np.unique(g["locus_id"].to_numpy(), return_inverse=True)
    sn, sd = np.bincount(inv, g[num].to_numpy(), len(loci)), np.bincount(inv, g[den].to_numpy(), len(loci))
    w = np.stack([np.bincount(rng.integers(0, len(loci), len(loci)), minlength=len(loci)) for _ in range(nb)])
    return np.percentile(1 - (w @ sn) / (w @ sd), [2.5, 97.5])


def combine():
    u = pd.concat([pd.read_csv(OUT / f"units_fold{f}.tsv.gz", sep="\t") for f in range(5)], ignore_index=True)
    st1 = pd.read_csv(RES / "stage1" / f"{TABLE}.tsv.gz", sep="\t", low_memory=False)
    u = u.merge(st1[["unit_id", "locus_id", "var_eps", "is_t2"] if "var_eps" in st1 and "is_t2" in st1 else ["unit_id", "locus_id"]],
                on="unit_id", how="left", validate="one_to_one")
    oof = pd.read_csv(RES / "cv_eval" / "oof_units.tsv.gz", sep="\t", low_memory=False)
    prim = (oof["table"] == TABLE) & (oof["weighting"] == "gls") & (oof["scope"] == SCOPE) & (oof["link"] == LINK)
    po = oof.loc[prim, ["unit_id", "eps_global_prof", "prof_loss", "prof_loss_lin", "var_eps", "is_t2"]].rename(
        columns={"eps_global_prof": "eps_global_prof_13", "prof_loss": "prof_loss_13", "prof_loss_lin": "prof_loss_lin_13"})
    u = u.drop(columns=[c for c in ["var_eps", "is_t2"] if c in u]).merge(po, on="unit_id", how="left", validate="one_to_one")
    chk = float((u["eps_global_prof_13"] - u["eps_global_prof_default"]).abs().max())
    print(f"default-inner held-out eps_global_prof reproduces 13/05 oof: max |diff| = {chk:.2e}", flush=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for ver, col, lcol in [("original (default inner)", "eps_global_prof_default", "prof_loss_default"),
                           ("original g, robust held-out inner", "eps_global_prof_robust_orig_g", "prof_loss_robust_orig_g"),
                           ("robust refit g, robust inner", "eps_global_prof_robust", "prof_loss_robust")]:
        res_ = u["eps_raw"] - u[col]
        z_raw, z_res = u["eps_raw"] / np.sqrt(u["var_eps"]), res_ / np.sqrt(u["var_eps"])
        t2m = u["is_t2"].fillna(False).astype(bool)
        lo, hi = _boot_ratio(u, lcol, "prof_loss_lin", rng)
        rows.append({"version": ver, "n": len(u), "improvement_profile": 1 - u[lcol].sum() / u["prof_loss_lin"].sum(),
                     "improvement_profile_lo": lo, "improvement_profile_hi": hi,
                     "r2_profile_decomp": 1 - np.sum(res_ ** 2) / np.sum((u["eps_raw"] - u["eps_raw"].mean()) ** 2),
                     "sum_res2_over_raw2": float(np.sum(res_ ** 2) / np.sum(u["eps_raw"] ** 2)),
                     "frac_abs_raw_gt_2se": float((z_raw.abs() > 2).mean()), "frac_abs_residual_gt_2se": float((z_res.abs() > 2).mean()),
                     "mean_abs_raw": u["eps_raw"].abs().mean(), "mean_abs_residual": res_.abs().mean(),
                     "sign_unchanged": float((np.sign(res_) == np.sign(u["eps_raw"])).mean()),
                     "t2_n": int(t2m.sum()), "t2_sum_res2_over_raw2": float(np.sum(res_[t2m] ** 2) / np.sum(u.loc[t2m, "eps_raw"] ** 2)),
                     "t2_mean_abs_raw": u.loc[t2m, "eps_raw"].abs().mean(), "t2_mean_abs_residual": res_[t2m].abs().mean(),
                     "t2_sign_unchanged": float((np.sign(res_[t2m]) == np.sign(u.loc[t2m, "eps_raw"])).mean())})
    dec = pd.DataFrame(rows)
    dec.to_csv(OUT / "decomposition_robust_vs_original.tsv", sep="\t", index=False)
    print(dec.round(4).T.to_string(), flush=True)

    # shadow results tree
    for sub in ["cv_eval", "significance", "benchmark"]:
        (SHADOW / sub).mkdir(parents=True, exist_ok=True)
    if not (SHADOW / "stage1").exists():
        os.symlink(RES / "stage1", SHADOW / "stage1")
    # significance: 07 unit tables with the profile residual + its measurement SE replaced by the robust versions
    m07 = importlib.import_module("07_significance")
    for f in range(5):
        a = pd.read_csv(RES / "significance" / f"units_{TABLE}_{SCOPE}_{LINK}_fold{f}.tsv.gz", sep="\t")
        b = u.loc[u["fold"] == f, ["unit_id", "eps_raw", "eps_global_prof_robust", "se_residual_prof_meas_robust"]]
        a = a.merge(b, on="unit_id", how="left", validate="one_to_one", suffixes=("", "_r"))
        assert a["eps_global_prof_robust"].notna().all() and np.allclose(a["eps_raw"], a["eps_raw_r"])
        a["eps_residual_prof_original"], a["se_residual_prof_meas_original"] = a["eps_residual_prof"], a["se_residual_prof_meas"]
        a["eps_residual_prof"] = a["eps_raw"] - a["eps_global_prof_robust"]
        a["se_residual_prof_meas"] = a["se_residual_prof_meas_robust"]
        a.drop(columns=["eps_raw_r", "eps_global_prof_robust", "se_residual_prof_meas_robust"]).to_csv(
            SHADOW / "significance" / f"units_{TABLE}_{SCOPE}_{LINK}_fold{f}.tsv.gz", sep="\t", index=False)
    m07.OUT = SHADOW / "significance"
    print("=== significance (robust profile residual; raw/residual-inversion/latent rows unchanged)", flush=True)
    m07.combine(TABLE, SCOPE, LINK)
    orig = pd.read_csv(RES / "significance" / f"summary_{TABLE}_{SCOPE}_{LINK}.tsv", sep="\t")
    rob = pd.read_csv(SHADOW / "significance" / f"summary_{TABLE}_{SCOPE}_{LINK}.tsv", sep="\t")
    sig = pd.concat([orig.assign(version="original"), rob.assign(version="robust")])
    sig = sig[sig["labels"].isin(["raw", "residual_prof"])]
    sig.to_csv(OUT / "significance_robust_vs_original.tsv", sep="\t", index=False)
    print(sig.round(3).to_string(index=False), flush=True)
    # overlap of the two residual_prof label sets
    la = pd.read_csv(RES / "significance" / f"labels_{TABLE}_{SCOPE}_{LINK}.tsv.gz", sep="\t", low_memory=False)
    lb = pd.read_csv(SHADOW / "significance" / f"labels_{TABLE}_{SCOPE}_{LINK}.tsv.gz", sep="\t", low_memory=False)
    m = la[["unit_id", "pos_residual_prof"]].merge(lb[["unit_id", "pos_residual_prof"]], on="unit_id", suffixes=("_orig", "_robust"))
    po_, pr_ = m["pos_residual_prof_orig"].astype(bool), m["pos_residual_prof_robust"].astype(bool)
    print(f"residual_prof positives: original {po_.sum()}, robust {pr_.sum()}, both {(po_ & pr_).sum()}, "
          f"only original {(po_ & ~pr_).sum()}, only robust {(~po_ & pr_).sum()}", flush=True)
    # cv_eval oof with robust profile columns for the primary model
    oo = oof.copy()
    rmap = u.set_index("unit_id")
    idx = oo.index[prim]
    oo.loc[idx, "eps_global_prof"] = rmap.loc[oo.loc[idx, "unit_id"], "eps_global_prof_robust"].to_numpy()
    oo.loc[idx, "eps_residual_prof"] = oo.loc[idx, "eps_raw"].to_numpy() - oo.loc[idx, "eps_global_prof"].to_numpy()
    oo.loc[idx, "prof_loss"] = rmap.loc[oo.loc[idx, "unit_id"], "prof_loss_robust"].to_numpy()
    oo.to_csv(SHADOW / "cv_eval" / "oof_units.tsv.gz", sep="\t", index=False)
    # T2 / T3 with the paper's evaluation code
    m09 = importlib.import_module("09_benchmark")
    m09.RES, m09.OUT = SHADOW, SHADOW / "benchmark"
    print("=== T2", flush=True)
    m09.t2()
    print("=== T3", flush=True)
    m09.t3()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    combine() if a.combine else run(a.fold)
