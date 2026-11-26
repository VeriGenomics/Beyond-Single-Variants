#!/usr/bin/env python3
"""Retry of the 14 half-data fits with a robust inner (per-unit latent) solve -- the fix suggested by 15/16.

Diagnosis from scripts 15/16:
  sigmoid : the per-unit problem min_{c,a,b} ||W(y - g(z))||^2 is multi-modal for units with haplotypes below the floor L
            (interior basin vs. saturated basin z -> -inf). The deterministic inverse-link initialisation picks a basin that
            depends on phi, so the profiled objective is DIScontinuous; Nelder-Mead stops at the edge of a jump, where the
            (smooth-part) envelope gradient is large -> the gradient sub-criterion fails.
  ispline : the batched LM leaves ~50-130 units per fit with |grad| > 1e-5 (some > 10), so the profile and its envelope
            gradient are inexact.
Fix (model, data, folds, criterion formula unchanged; only the numerical solution of the inner problem changes, making the
profiled objective the actual profile likelihood min over all latent values):
  inner = per unit, best of several deterministic initialisations (sigmoid: inverse link with clip margins
          {1e-2 (original), 1e-1, 1e-4}; ispline: inverse link; both x {first-three-haplotype, least-squares-additive}
          latent projections), each solved by the original LM (300 it) + LM polish (<= 20000 it) on units with |grad| > 1e-10,
          then a per-unit L-BFGS-B fallback for units still > 1e-5; lowest loss per unit wins. Deterministic in phi.
  outer = L-BFGS-B (fit_link tolerances ftol 1e-12, gtol 1e-7; maxiter 3000) with the envelope gradient from the original
          optimum (15 reproduce stage) and from every deterministic init of fit_link (sigmoid: 4 margins; ispline: default + 1
          random), best loss wins. ge.fit_link's `converged` formula is applied unchanged.
  certificate = ring/sphere scan of f around the optimum (no decrease in any direction at radii 1e-5..1e-3).
Held-out: eps_global_prof with the robust inner under the original g and under the refitted g.
Usage: 17_robust_inner_refit.py --task i ; 17_robust_inner_refit.py --combine
"""
from __future__ import annotations

import argparse
import glob
import importlib
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

import lib_ge as ge
from lib_io import SEED

m15 = importlib.import_module("15_convergence_audit")
m14 = m15.m14
OUT = m15.OUT / "robust_refit"
OUT.mkdir(parents=True, exist_ok=True)
C, MIX = m15.C, ge.MIX
MIXP = torch.linalg.pinv(MIX)          # (3,4): least-squares additive projection of latent haplotype values


class RobustMixin:
    SIG_DELTAS = [1e-2, 1e-1, 1e-4]

    def _inits(self, phi):
        lk = self.link_np(phi)
        Y = self.Y.numpy()
        Zs = [lk.ginv_np(Y, dl)[0] for dl in self.SIG_DELTAS] if lk.kind == "sigmoid" else [lk.ginv_np(Y)[0]]
        out = []
        for Z in Zs:
            Zt = torch.tensor(Z)
            out.append(torch.stack([Zt[:, 0], Zt[:, 1] - Zt[:, 0], Zt[:, 2] - Zt[:, 0]], 1))
            out.append(Zt @ MIXP.T)
        return out

    def _uloss(self, lat, phi, idx=None):
        Y, W = (self.Y, self.W) if idx is None else (self.Y[idx], self.W[idx])
        r = torch.einsum("nij,nj->ni", W, Y - self.g(lat @ MIX.T, phi))
        return (r ** 2).sum(1)

    def inner(self, phi, n_iter=300):
        phi = torch.as_tensor(phi).detach()
        gfun = lambda Z: self.g(Z, phi)
        best_lat, best_loss, best_k = None, None, None
        n_pol = 0
        for k, lat in enumerate(self._inits(phi)):
            lat, g, _ = m15._lm(gfun, self.Y, self.W, lat, n_iter, 5, 1e-9)
            idx = torch.nonzero(g > 1e-10).squeeze(1)
            if len(idx):
                n_pol += len(idx)
                sub, _, _ = m15._lm(gfun, self.Y[idx], self.W[idx], lat[idx].clone(), 20000, 200, 1e-10)
                lat = lat.clone()
                lat[idx] = sub
            with torch.no_grad():
                loss = self._uloss(lat, phi)
            if best_lat is None:
                best_lat, best_loss, best_k = lat.clone(), loss.clone(), torch.zeros(len(lat), dtype=torch.long)
            else:
                better = loss < best_loss - 1e-12
                best_lat = torch.where(better[:, None], lat, best_lat)
                best_loss = torch.where(better, loss, best_loss)
                best_k = torch.where(better, torch.full_like(best_k, k), best_k)
        g = m15.unit_grad(self, best_lat, phi)
        idx = torch.nonzero(g > 1e-5).squeeze(1).tolist()
        n_fb, n_fb_improved = len(idx), 0
        for j in idx:                                   # per-unit fallback
            Yj, Wj = self.Y[j:j + 1], self.W[j:j + 1]

            def fj(x):
                lt = torch.tensor(x).reshape(1, 3).requires_grad_(True)
                r = torch.einsum("nij,nj->ni", Wj, Yj - self.g(lt @ MIX.T, phi))
                v = (r ** 2).sum()
                gr, = torch.autograd.grad(v, lt)
                return float(v), gr.numpy().ravel()
            x0 = best_lat[j].numpy().copy()
            res = minimize(fj, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-10})
            if res.fun < float(best_loss[j]) - 1e-12:
                best_lat[j] = torch.tensor(res.x)
                best_loss[j] = res.fun
                n_fb_improved += 1
        g = m15.unit_grad(self, best_lat, phi)
        self.unit_grad = g
        self.inner_max_grad = float(g.max())
        self.inner_unconverged = int((g > 1e-5).sum())
        self.basin = best_k
        self.n_basin_switched = int((best_k > 0).sum())
        self.n_fallback, self.n_fallback_improved, self.n_polished = n_fb, n_fb_improved, n_pol
        self.lat = best_lat.detach()
        return self.lat


class RobustProfile(RobustMixin, ge._Profile):
    pass


class RobustFixed(RobustMixin, ge._FixedProfile):
    pass


def heldout_profile_robust(link, Y, W):
    fp = RobustFixed(link, np.asarray(Y, float), W)
    lat = fp.inner(torch.zeros(1))
    with torch.no_grad():
        G = fp.g(lat @ MIX.T, None).numpy()
        loss = fp.unit_loss(lat, None).numpy()
    return {"loss": loss, "eps_global_prof": G @ ge.CONTRAST, "inner_unconverged": fp.inner_unconverged,
            "n_basin_switched": fp.n_basin_switched, "basin": fp.basin.numpy()}


def run(i):
    t_start = time.time()
    rep15 = json.load(open(m15.OUT / f"task{i:03d}.json"))
    split, direction, link, fold = m15.task_coords(i)
    d, rh, pos, covh = m14.load_halves()
    A, Bh = rh["A"][split][:, pos].T, rh["B"][split][:, pos].T
    Yf, Yo = (A, Bh) if direction == "A->B" else (Bh, A)
    ok = np.isfinite(A).all(1) & np.isfinite(Bh).all(1)
    folds = d["outer_fold"].to_numpy()
    tr, te = ok & (folds != fold), ok & (folds == fold)
    W, Wte = ge.whitening(covh[tr], tr.sum()), ge.whitening(covh[te], te.sum())
    Ytr, Yte = Yf[tr], Yf[te]
    n = int(tr.sum())
    lam, n_knots = (1e-2, 5) if link == "ispline" else (0.0, 4)
    st = m15.setup(link, Ytr, lam, n_knots)
    x_orig = np.array(rep15["original"]["x"])
    rep = {"task": i, "split": split, "direction": direction, "link": link, "fold": fold, "n_train": n}

    def prof_new():
        return RobustProfile(link, Ytr, W, lam, link0=st["link0"], cap=st["cap"])

    # objective at the original optimum under the robust inner
    p0 = prof_new()
    f_orig, g_orig = p0.fun_grad(x_orig)
    rep["at_original"] = {"loss_robust": f_orig, "loss_original_reported": rep15["original"]["loss"],
                          "grad_max": float(np.abs(g_orig).max()), "inner_unconverged": p0.inner_unconverged,
                          "n_basin_switched": p0.n_basin_switched, "n_fallback": p0.n_fallback, "n_fallback_improved": p0.n_fallback_improved}
    print(f"[0] task{i} {link}: at original x robust loss {f_orig:.6f} (reported {rep15['original']['loss']:.6f}); "
          f"|grad|={np.abs(g_orig).max():.3g}; inner_unconv={p0.inner_unconverged}; basin-switched units={p0.n_basin_switched}; "
          f"fallback {p0.n_fallback_improved}/{p0.n_fallback}", flush=True)

    runs = []

    def lbfgs(start, label):
        p = prof_new()
        t0 = time.time()
        res = minimize(p.fun_grad, start, jac=True, method="L-BFGS-B", bounds=st["bounds"],
                       options={"maxiter": 3000, "ftol": 1e-12, "gtol": 1e-7, "maxls": 50})
        tot, grad = p.fun_grad(res.x)
        runs.append({"label": label, "start": np.asarray(start).tolist(), "x": res.x.tolist(), "loss": tot, "grad": grad.tolist(),
                     "success": bool(res.success), "message": str(res.message), "nit": int(res.nit), "nfev": int(res.nfev),
                     "inner_unconverged": p.inner_unconverged, "n_basin_switched": p.n_basin_switched, "seconds": time.time() - t0,
                     "_lat": p.lat.clone()})
        print(f"[1] {label}: loss={tot:.6f} success={res.success} ({res.message}) nit={res.nit} nfev={res.nfev} "
              f"|grad|={np.abs(grad).max():.3g} inner_unconv={p.inner_unconverged} basin_sw={p.n_basin_switched} "
              f"sec={time.time() - t0:.0f}", flush=True)

    lbfgs(x_orig, "from original optimum")
    if link == "sigmoid":
        for k, init in enumerate(st["inits"]):
            lbfgs(init, f"margin init {k}")
    else:
        rng = np.random.default_rng(SEED + fold)
        lbfgs(np.full(st["link0"].nb, math.log(math.e - 1)), "default init")
        lbfgs(math.log(math.e - 1) + rng.normal(0, 0.7, st["link0"].nb), "random init")
    best = min(runs, key=lambda r: r["loss"])
    xb = np.array(best["x"])
    crit = m15.criterion(link, xb, np.array(best["grad"]), best["loss"], n, best["inner_unconverged"], best["success"], st["bounds"])
    pb = prof_new()
    lk1 = pb.link_np(torch.tensor(xb))
    if link == "ispline":
        Zt = best["_lat"].numpy() @ MIX.numpy().T
        sp = float(Zt.max() - Zt.min())
        lk1.zlo, lk1.zhi = float(Zt.min() - 0.05 * sp), float(Zt.max() + 0.05 * sp)
    rep["refit"] = {"runs": [{k: v for k, v in r.items() if k != "_lat"} for r in runs], "best_label": best["label"], "loss": best["loss"],
                    "params": lk1.params(), "criterion": crit, "delta_loss_vs_original_x_robust": best["loss"] - f_orig,
                    "run_loss_spread": float(max(r["loss"] for r in runs) - min(r["loss"] for r in runs))}
    print(f"[1] best={best['label']} loss={best['loss']:.6f} (original x, robust inner: {f_orig:.6f}) criterion={json.dumps(crit)}",
          flush=True)

    # certificate: ring / sphere scan
    f = lambda x: pb.fun_grad(np.asarray(x, float))[0]
    f0 = f(xb)
    k = len(xb)
    if k == 2:
        ang = np.linspace(0, 2 * np.pi, 17)[:-1]
        dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
    else:
        rs = np.random.default_rng(SEED + i)
        dirs = np.concatenate([np.eye(k), -np.eye(k), rs.normal(size=(16, k))])
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    ring = []
    for r in [1e-5, 1e-4, 1e-3]:
        vals = np.array([f(xb + r * dv) - f0 for dv in dirs])
        ring.append({"radius": r, "min_delta_f": float(vals.min()), "n_decrease": int((vals < -1e-9).sum()), "n_dirs": len(dirs)})
    rep["ring"] = ring
    print(f"[2] ring {json.dumps(ring)}", flush=True)

    # stability (sigmoid): Hessian -> SE of (L, U)
    lk0 = m15.ge.link_from_params(link, rep15["original"]["params"])
    if link == "sigmoid":
        h = 5e-3
        H = np.zeros((2, 2))
        for a in range(2):
            ea = np.eye(2)[a] * h
            H[a, a] = (f(xb + ea) - 2 * f0 + f(xb - ea)) / h ** 2
        eb = np.eye(2)[1] * h
        ea = np.eye(2)[0] * h
        H[0, 1] = H[1, 0] = (f(xb + ea + eb) - f(xb + ea - eb) - f(xb - ea + eb) + f(xb - ea - eb)) / (4 * h * h)
        cov_phi = 2 * np.linalg.inv(H)

        def LU(x):
            Lt, Ut = ge._sig_forward(torch.tensor(x), st["cap"])
            return np.array([float(Lt), float(Ut)])
        Jm = np.stack([(LU(xb + e) - LU(xb - e)) / 2e-6 for e in np.eye(2) * 1e-6], 1)
        se = np.sqrt(np.clip(np.diag(Jm @ cov_phi @ Jm.T), 0, None))
        rep["stability"] = {"hessian_posdef": bool(np.all(np.linalg.eigvalsh(H) > 0)), "se_L": float(se[0]), "se_U": float(se[1]),
                            "L_orig": lk0.L, "U_orig": lk0.U, "L_new": lk1.L, "U_new": lk1.U,
                            "dL_over_se": float((lk1.L - lk0.L) / se[0]), "dU_over_se": float((lk1.U - lk0.U) / se[1])}
    else:
        lk0.zlo, lk0.zhi = rep15["original"]["params"]["zlo"], rep15["original"]["params"]["zhi"]
        zg = np.linspace(min(lk0.zlo, lk1.zlo), max(lk0.zhi, lk1.zhi), 400)
        dg = lk1.g_np(zg) - lk0.g_np(zg)
        rep["stability"] = {"max_abs_g_diff": float(np.abs(dg).max()), "max_abs_g_diff_frac_span": float(np.abs(dg).max() / (lk0.y_hi - lk0.y_lo))}
    print(f"[3] {json.dumps(rep['stability'])}", flush=True)

    # held-out
    h_orig = heldout_profile_robust(lk0, Yte, Wte)
    h_new = heldout_profile_robust(lk1, Yte, Wte)
    hl = ge.heldout_profile(ge.LinearLink(), Yte, Wte)
    s14 = pd.read_csv(m14.OUT / f"split{split}_{direction.replace('->', '')}_{link}.tsv.gz", sep="\t")
    s14 = s14[s14["fold"] == fold].reset_index(drop=True)
    uid = d.loc[te, "unit_id"].to_numpy()
    assert (s14["unit_id"].to_numpy() == uid).all()
    o = pd.DataFrame({"unit_id": uid, "cell_type": d.loc[te, "cell_type"].to_numpy(), "locus_id": d.loc[te, "locus_id"].to_numpy(),
                      "split": split, "direction": direction, "link": link, "fold": fold,
                      "eps_raw_fit": Yte @ C, "eps_raw_other": Yo[te] @ C, "eps_g_14stored": s14["eps_global_prof_fit"].to_numpy(),
                      "eps_g_orig_robust": h_orig["eps_global_prof"], "eps_g_new_robust": h_new["eps_global_prof"],
                      "eps_inv_new": ge.heldout(lk1, Yte)["eps_global"], "basin_orig_g": h_orig["basin"], "basin_new_g": h_new["basin"],
                      "prof_loss_14": s14["prof_loss_fit"].to_numpy(), "prof_loss_orig_robust": h_orig["loss"],
                      "prof_loss_new_robust": h_new["loss"], "prof_loss_lin": hl["loss"]})
    cmp = {"heldout_inner_unconverged_orig_g": h_orig["inner_unconverged"], "heldout_inner_unconverged_new_g": h_new["inner_unconverged"],
           "heldout_basin_switched_orig_g": h_orig["n_basin_switched"], "heldout_basin_switched_new_g": h_new["n_basin_switched"],
           "heldout_loss_14_minus_robust_orig_g": float((o.prof_loss_14 - o.prof_loss_orig_robust).sum()),
           "heldout_n_units_loss_improved_gt_1e-6": int(((o.prof_loss_14 - o.prof_loss_orig_robust) > 1e-6).sum())}
    for a, b in [("eps_g_14stored", "eps_g_orig_robust"), ("eps_g_14stored", "eps_g_new_robust")]:
        dlt = o[b] - o[a]
        cmp[f"{b}_vs_{a}"] = {"max_abs": float(dlt.abs().max()), "rms": float(np.sqrt((dlt ** 2).mean())),
                              "rms_rel_to_sd": float(np.sqrt((dlt ** 2).mean()) / o[a].std()), "n_abs_gt_0.01": int((dlt.abs() > 0.01).sum()),
                              "corr": float(np.corrcoef(o[a], o[b])[0, 1])}
    for col in ["eps_g_14stored", "eps_g_orig_robust", "eps_g_new_robust"]:
        cmp[f"corr_{col}_vs_eps_raw_other"] = float(np.corrcoef(o[col], o["eps_raw_other"])[0, 1])
    rep["heldout"] = cmp
    rep["seconds_total"] = time.time() - t_start
    print(f"[4] {json.dumps(cmp)}", flush=True)
    o.to_csv(OUT / f"task{i:03d}.tsv.gz", sep="\t", index=False)
    json.dump(m15.jsonable(rep), open(OUT / f"task{i:03d}.json", "w"), indent=1, default=str)
    print(f"done task{i} in {time.time() - t_start:.0f}s", flush=True)


DEGENERATE_U = 15.0  # all non-degenerate sigmoid fits have U in 7.85-8.70 (log2)


def combine():
    js = {int(p.split("task")[-1][:3]): json.load(open(p)) for p in sorted(glob.glob(str(OUT / "task[0-9][0-9][0-9].json")))}
    j15 = {int(p.split("task")[-1][:3]): json.load(open(p)) for p in sorted(glob.glob(str(m15.OUT / "task[0-9][0-9][0-9].json")))}
    print(f"{len(js)} robust jsons; missing {sorted(set(range(200)) - set(js))}", flush=True)
    rows = []
    for i, r in js.items():
        r["split"], r["direction"], r["link"], r["fold"] = m15.task_coords(i)
        c1, c0 = r["refit"]["criterion"], j15[i]["original"]["criterion"]
        ring = pd.DataFrame(r["ring"])
        row = {"task": i, "link": r["link"], "split": r["split"], "direction": r["direction"], "fold": r["fold"],
               "orig_converged": c0["converged"], "robust_converged": c1["converged"], "robust_scipy_success": c1["scipy_success"],
               "robust_pg_ok": c1["pg_ok"], "robust_inner_ok": c1["inner_ok"], "robust_max_abs_proj_grad": c1["max_abs_proj_grad"],
               "thr_proj_grad": c1["thr_proj_grad"], "robust_inner_unconverged": c1["inner_unconverged_units"],
               "robust_best_run": r["refit"]["best_label"], "robust_run_loss_spread": r["refit"]["run_loss_spread"],
               "ring_n_decrease": int(ring["n_decrease"].sum()), "ring_min_delta_f": float(ring["min_delta_f"].min()),
               "loss_orig_reported": r["at_original"]["loss_original_reported"], "loss_orig_robust": r["at_original"]["loss_robust"],
               "loss_robust_refit": r["refit"]["loss"], "delta_loss_refit_vs_orig_robust": r["refit"]["delta_loss_vs_original_x_robust"],
               "train_basin_switched_at_orig": r["at_original"]["n_basin_switched"],
               "heldout_basin_switched_orig_g": r["heldout"]["heldout_basin_switched_orig_g"],
               "heldout_units_improved": r["heldout"]["heldout_n_units_loss_improved_gt_1e-6"],
               "eps_rms_diff_new_vs_14": r["heldout"]["eps_g_new_robust_vs_eps_g_14stored"]["rms"],
               "eps_rms_rel_sd_new_vs_14": r["heldout"]["eps_g_new_robust_vs_eps_g_14stored"]["rms_rel_to_sd"],
               "eps_max_abs_diff_new_vs_14": r["heldout"]["eps_g_new_robust_vs_eps_g_14stored"]["max_abs"],
               "eps_n_abs_gt_0.01_new_vs_14": r["heldout"]["eps_g_new_robust_vs_eps_g_14stored"]["n_abs_gt_0.01"],
               "eps_corr_new_vs_14": r["heldout"]["eps_g_new_robust_vs_eps_g_14stored"]["corr"]}
        row |= {k: v for k, v in r["stability"].items() if k != "hessian_phi"}
        rows.append(row)
    t = pd.DataFrame(rows).sort_values("task")
    t.to_csv(OUT / "robust_convergence_by_fit.tsv", sep="\t", index=False)
    agg = {"n": ("task", "size"), "orig_converged": ("orig_converged", "sum"), "robust_converged": ("robust_converged", "sum"),
           "robust_scipy_fail": ("robust_scipy_success", lambda x: int((~x).sum())), "robust_pg_fail": ("robust_pg_ok", lambda x: int((~x).sum())),
           "robust_inner_fail": ("robust_inner_ok", lambda x: int((~x).sum())),
           "fits_with_ring_decrease": ("ring_n_decrease", lambda x: int((x > 0).sum())),
           "delta_loss_min": ("delta_loss_refit_vs_orig_robust", "min"), "delta_loss_median": ("delta_loss_refit_vs_orig_robust", "median"),
           "eps_rms_rel_sd_max": ("eps_rms_rel_sd_new_vs_14", "max"), "eps_rms_rel_sd_median": ("eps_rms_rel_sd_new_vs_14", "median"),
           "eps_corr_min": ("eps_corr_new_vs_14", "min")}
    summ = t.groupby("link").agg(**agg).reset_index()
    summ.to_csv(OUT / "robust_convergence_summary.tsv", sep="\t", index=False)
    print(summ.T.to_string(), flush=True)

    u = pd.concat([pd.read_csv(p, sep="\t") for p in sorted(glob.glob(str(OUT / "task[0-9][0-9][0-9].tsv.gz")))], ignore_index=True)
    u = u.merge(t[["split", "direction", "link", "fold", "orig_converged", "robust_converged", "U_orig"]],
                on=["split", "direction", "link", "fold"], how="left")
    # degenerate original fits (sigmoid upper asymptote far outside the range of all other fits; tasks 4, 13, 14): only these
    # fits' g replaced by the robust refit, all other fits as stored by 14
    degen = (u["link"] == "sigmoid").to_numpy() & (u["U_orig"].to_numpy() > DEGENERATE_U)
    u["eps_g_14_degen_fixed"] = np.where(degen, u["eps_g_new_robust"], u["eps_g_14stored"])
    print("degenerate fits:", sorted(t.loc[(t["link"] == "sigmoid") & (t["U_orig"] > DEGENERATE_U), "task"].tolist()), flush=True)
    d, rh, pos, covh = m14.load_halves()
    se = pd.Series(np.sqrt(np.einsum("i,kij,j->k", C, covh, C)), index=d["unit_id"])
    keyidx = pd.Series(np.arange(len(rh["keys"])), index=rh["keys"])
    y00 = np.full(len(u), np.nan)
    for (s, dr), idx in u.groupby(["split", "direction"]).groups.items():
        half = rh["A"][s] if dr == "A->B" else rh["B"][s]
        y00[np.asarray(idx)] = half[0, keyidx.loc[u.loc[idx, "unit_id"]].to_numpy()]
    u["y00_fit"] = y00
    u["z_fit"] = u["eps_raw_fit"] / se.loc[u["unit_id"]].to_numpy()
    versions = {"14 stored (reported)": "eps_g_14stored", "14 stored, 3 degenerate fits replaced by robust refit": "eps_g_14_degen_fixed",
                "original g, robust held-out inner": "eps_g_orig_robust",
                "robust refit g, robust held-out inner": "eps_g_new_robust"}
    rng = np.random.default_rng(SEED)
    res = []
    for link, g in u.groupby("link"):
        g = g.reset_index(drop=True)
        strata = m14._strata(g)
        subsets = {"all fits": np.ones(len(g), bool), "fits converged originally": g["orig_converged"].to_numpy(bool),
                   "fits converged after robust refit": g["robust_converged"].to_numpy(bool)}
        for sname, sm in subsets.items():
            for name, m in strata.items():
                gm = g[m & sm]
                if len(gm) < 50:
                    continue
                loci, inv = np.unique(gm["locus_id"].to_numpy(), return_inverse=True)
                wts = np.stack([np.bincount(rng.integers(0, len(loci), len(loci)), minlength=len(loci)) for _ in range(1000)])
                eF, eO = gm["eps_raw_fit"].to_numpy(), gm["eps_raw_other"].to_numpy()
                bs_ref, sh_ref = None, None
                for vname, col in versions.items():
                    eG = gm[col].to_numpy()
                    cols = [np.ones_like(eF), eF, eG, eO, eF * eO, eG * eO, eF * eF, eG * eG, eO * eO]
                    S = np.stack([np.bincount(inv, c, len(loci)) for c in cols], 1)
                    _, sh = m15._share_stats(S.sum(0)[None])
                    _, bs = m15._share_stats(wts @ S)
                    if bs_ref is None:
                        bs_ref, sh_ref = bs, sh[0]
                    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                    dlo, dhi = np.nanpercentile(bs - bs_ref, [2.5, 97.5])
                    res.append({"link": link, "subset": sname, "stratum": name, "version": vname, "n_unit_splits": len(gm),
                                "n_fits": gm[["split", "direction", "fold"]].drop_duplicates().shape[0], "n_loci": len(loci),
                                "share_g": float(sh[0]), "share_g_lo": lo, "share_g_hi": hi, "diff_vs_14stored": float(sh[0] - sh_ref),
                                "diff_lo": dlo, "diff_hi": dhi})
    r = pd.DataFrame(res)
    r.to_csv(OUT / "reproducible_share_robust.tsv", sep="\t", index=False)
    show = r[r["stratum"].isin(["all units", "|z_F| > 1.96 and |eps_F| > 0.25"])]
    print(show[["link", "subset", "stratum", "version", "n_fits", "share_g", "share_g_lo", "share_g_hi", "diff_vs_14stored", "diff_lo",
                "diff_hi"]].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int)
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    combine() if a.combine else run(a.task)
