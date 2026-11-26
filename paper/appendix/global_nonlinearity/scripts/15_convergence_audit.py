#!/usr/bin/env python3
"""Convergence audit of the half-data fits of 14_split_half_profile.py (164/200 missed the strict `converged` flag).

Nothing produced by 14 is modified; all output goes to results/convergence_audit/.
Task i in 0..199 -> (split, direction, link, fold), i = ((split * 2 + dir) * 2 + link) * 5 + fold.

A  reproduce : rerun ge.fit_link exactly as 14 (same arguments and seed), logging every profile evaluation (phi, loss,
               |grad|, inner stats); record which sub-criterion of `converged` failed; check that the held-out
               eps_global_prof equals the value stored by 14.
B  inner     : at the original optimum, per-unit inner (LM) gradients; characterise units with |grad| > 1e-5 and re-solve them
               with a long LM to measure how much their loss / fitted interaction actually changes.
C  retry     : same model, data, fold and criterion formula; better optimiser:
                 * strict inner solve: the original batched LM (300 it) followed by continued LM on the units still above
                   |grad| 1e-10 (up to 20000 it, patience 200); deterministic in phi, no warm starts;
                 * sigmoid: L-BFGS-B (maxiter 3000, ftol 1e-12, gtol 1e-7 = fit_link L-BFGS-B tolerances) with the envelope gradient from the original optimum and from all 4 deterministic
                   margin inits (as in the full-data fits), plus Nelder-Mead (maxfev 1500) from the original optimum
                   followed by L-BFGS-B; inits use only the FIT half (full-data fits saw the other half -> not used);
                 * ispline: L-BFGS-B (maxiter 3000) from the original optimum, the default init and one random init.
               The `converged` formula of ge.fit_link is applied unchanged to the retried optimum.
D  stability : sigmoid: finite-difference Hessian of the profiled loss -> SE of (L, U); ispline: max |g_orig - g_new|.
E  validate  : held-out eps_global_prof under (original g, original inner) [= 14], (original g, strict inner),
               (retried g, strict inner); inversion eps_global under original and retried g.
--combine    : convergence tables; reproducible-share decomposition (14's strata and estimator) for each version with
               paired locus-bootstrap CIs (same resamples across versions) and on subsets of fits by convergence status.
Usage: 15_convergence_audit.py --task i [--quick] ; 15_convergence_audit.py --combine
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
from lib_io import RES, SEED

m14 = importlib.import_module("14_split_half_profile")
OUT = RES / "convergence_audit"
OUT.mkdir(parents=True, exist_ok=True)
C = np.array([1., -1., -1., 1.])
MIX = ge.MIX
DIRS, LINKS = ["A->B", "B->A"], ["sigmoid", "ispline"]

# ------------------------------------------------------------------ evaluation trace (monkeypatched logging only)
TRACE, STAGE = [], ["reproduce"]
_orig_fun_grad = ge._Profile.fun_grad
_SEQ = [0]


def _logged_fun_grad(self, phi_np):
    tot, g = _orig_fun_grad(self, phi_np)
    if not hasattr(self, "_seq"):          # id() can be reused after garbage collection -> explicit sequence number
        _SEQ[0] += 1
        self._seq = _SEQ[0]
    TRACE.append({"stage": STAGE[0], "prof": self._seq, "phi": json.dumps([float(x) for x in np.atleast_1d(phi_np)]),
                  "loss": tot, "grad_max": float(np.abs(g).max()), "inner_max_grad": self.inner_max_grad,
                  "inner_unconverged": self.inner_unconverged, "t": time.time()})
    return tot, g


ge._Profile.fun_grad = _logged_fun_grad


# ------------------------------------------------------------------ strict inner solve
def _lm(gfun, Y, W, lat, n_iter, patience, gtol, zclip=40.0):
    """Same LM update as ge._Profile.inner, on a subset; returns lat, final per-unit max|J^T r| AT the returned lat."""
    def uloss(l):
        r = torch.einsum("nij,nj->ni", W, Y - gfun(l @ MIX.T))
        return (r ** 2).sum(1)

    def jtr(l):
        Z = (l @ MIX.T).clone().requires_grad_(True)
        G = gfun(Z)
        gp = torch.autograd.grad(G.sum(), Z)[0].detach()
        r = torch.einsum("nij,nj->ni", W, Y - G.detach())
        J = -torch.einsum("nij,nj,jk->nik", W, gp, MIX)
        return J, r, torch.einsum("nki,nk->ni", J, r)

    with torch.no_grad():
        cur = uloss(lat)
    mu = torch.full((len(Y),), 1e-3)
    stall, it = 0, 0
    for it in range(n_iter):
        J, r, Jtr = jtr(lat)
        if float(Jtr.abs().max()) < gtol or stall >= patience:
            break
        JtJ = J.transpose(1, 2) @ J
        A = JtJ + (mu[:, None, None] * (torch.diagonal(JtJ, dim1=1, dim2=2).unsqueeze(-1) * torch.eye(3) + 1e-9 * torch.eye(3)))
        step = -torch.linalg.solve(A, Jtr.unsqueeze(-1)).squeeze(-1)
        new = lat + step
        new = torch.where(((new @ MIX.T).abs() > zclip).any(1, keepdim=True), lat + 0.5 * step, new)
        with torch.no_grad():
            nl = uloss(new)
        acc = nl <= cur
        prev = float(cur.sum())
        lat = torch.where(acc[:, None], new, lat)
        cur = torch.where(acc, nl, cur)
        mu = torch.where(acc, mu * 0.3, mu * 10.0).clamp(1e-10, 1e10)
        stall = stall + 1 if (prev - float(cur.sum())) < 1e-15 * max(1.0, prev) else 0
    _, _, Jtr = jtr(lat)
    return lat.detach(), Jtr.abs().max(1).values.detach(), it


def unit_grad(prof, lat, phi):
    """Per-unit max |J^T r| at the given latent (not at the start of the last LM iteration as ge reports)."""
    _, g, _ = _lm(lambda Z: prof.g(Z, phi), prof.Y, prof.W, lat, 0, 0, 0.0)
    return g


class StrictMixin:
    POLISH_ITERS, PATIENCE, GTOL = 20000, 200, 1e-10

    def inner(self, phi, n_iter=300):
        phi = torch.as_tensor(phi).detach()
        lat = super().inner(phi, n_iter)                       # identical to the original solve
        g = unit_grad(self, lat, phi)
        idx = torch.nonzero(g > self.GTOL).squeeze(1)
        self.n_polished = int(len(idx))
        if len(idx):
            sub, gs, _ = _lm(lambda Z: self.g(Z, phi), self.Y[idx], self.W[idx], lat[idx].clone(), self.POLISH_ITERS,
                             self.PATIENCE, self.GTOL)
            lat = lat.clone()
            lat[idx] = sub
            g = g.clone()
            g[idx] = gs
        self.unit_grad = g
        self.inner_max_grad = float(g.max())
        self.inner_unconverged = int((g > 1e-5).sum())
        self.lat = lat
        return lat


class StrictProfile(StrictMixin, ge._Profile):
    pass


class StrictFixed(StrictMixin, ge._FixedProfile):
    pass


def heldout_profile_strict(link, Y, W):
    fp = StrictFixed(link, np.asarray(Y, float), W)
    lat = fp.inner(torch.zeros(1))
    with torch.no_grad():
        G = fp.g(lat @ MIX.T, None).numpy()
        loss = fp.unit_loss(lat, None).numpy()
    return {"loss": loss, "eps_global_prof": G @ ge.CONTRAST, "inner_unconverged": fp.inner_unconverged,
            "inner_max_grad": fp.inner_max_grad}


# ------------------------------------------------------------------ fit_link set-up replicated for the retry
def setup(kind, Y, lam, n_knots, cap_factor=50.0):
    ymin, ymax = float(np.nanmin(Y)), float(np.nanmax(Y))
    rngy = ymax - ymin
    if kind == "sigmoid":
        cap = math.log(cap_factor * rngy)
        margins = [0.05, 0.3, 1.5, 8.0]
        inits = [np.array([ymin - m * rngy, math.log((ymax + m * rngy) - (ymin - m * rngy))]) for m in margins]
        bounds = [(ymin - cap_factor * rngy, ymax), (math.log(1e-3 * rngy), cap)]
        return dict(cap=cap, link0=None, inits=inits, bounds=bounds, rngy=rngy, lam=0.0)
    link0 = ge.ISplineLink(n_knots, np.nanquantile(Y, 0.01), np.nanquantile(Y, 0.99))
    return dict(cap=None, link0=link0, inits=None, bounds=[(-12.0, 8.0)] * link0.nb, rngy=rngy, lam=lam)


def criterion(kind, x, grad, loss, n, inner_unconv, success, bounds):
    """The `converged` rule of ge.fit_link, unchanged (projection only for the sigmoid, as there)."""
    pg = np.abs(grad).copy()
    if kind == "sigmoid":
        for j, (lo, hi) in enumerate(bounds):
            if (x[j] >= hi - 1e-6 and grad[j] < 0) or (x[j] <= lo + 1e-6 and grad[j] > 0):
                pg[j] = 0.0
    thr_pg = 0.05 * max(1.0, loss / n) * math.sqrt(n)
    thr_in = max(1, 0.001 * n)
    out = {"scipy_success": bool(success), "max_abs_proj_grad": float(pg.max()), "thr_proj_grad": thr_pg,
           "pg_ok": bool(pg.max() < thr_pg), "inner_unconverged_units": int(inner_unconv), "thr_inner": thr_in,
           "inner_ok": bool(inner_unconv <= thr_in)}
    out["converged"] = out["scipy_success"] and out["pg_ok"] and out["inner_ok"]
    return out


def phi_of(kind, link, st):
    """Optimiser coordinates of a fitted link (inverse of _sig_forward / softplus parametrisation)."""
    if kind == "sigmoid":
        beta = math.log(link.U - link.L)
        z = st["cap"] - beta                          # softplus(cap - theta1) = cap - beta
        theta1 = st["cap"] - (z + math.log(-math.expm1(-z)))      # softplus^-1
        return np.array([link.L, theta1])
    raise ValueError


def task_coords(i):
    rest, fold = divmod(i, 5)
    rest, li = divmod(rest, 2)
    split, di = divmod(rest, 2)
    return split, DIRS[di], LINKS[li], fold


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items() if not (k in ("link", "latent") and not isinstance(v, str))}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


# ------------------------------------------------------------------ one task
def run(i, quick=False):
    t_start = time.time()
    split, direction, link, fold = task_coords(i)
    d, rh, pos, covh = m14.load_halves()
    A, Bh = rh["A"][split][:, pos].T, rh["B"][split][:, pos].T
    Yf, Yo = (A, Bh) if direction == "A->B" else (Bh, A)
    ok = np.isfinite(A).all(1) & np.isfinite(Bh).all(1)
    folds = d["outer_fold"].to_numpy()
    tr, te = ok & (folds != fold), ok & (folds == fold)
    if quick:   # plumbing test only
        tr &= np.cumsum(tr) <= 600
        te &= np.cumsum(te) <= 150
    W = ge.whitening(covh[tr], tr.sum())
    Wte = ge.whitening(covh[te], te.sum())
    Ytr, Yte = Yf[tr], Yf[te]
    n = int(tr.sum())
    lam, n_knots = (1e-2, 5) if link == "ispline" else (0.0, 4)
    rep = {"task": i, "split": split, "direction": direction, "link": link, "fold": fold, "n_train": n, "n_test": int(te.sum()),
           "quick": quick}

    # ---- A: reproduce 14 exactly
    STAGE[0] = "reproduce"
    if link == "ispline":
        fit = ge.fit_link("ispline", Ytr, W, lam=1e-2, n_knots=5, n_restarts=1, seed=SEED + fold,
                          **({"max_iter": 5} if quick else {}))
    else:
        fit = ge.fit_link(link, Ytr, W, n_restarts=2, seed=SEED + fold)
    lk0 = fit["link"]
    tr_rep = pd.DataFrame([t for t in TRACE if t["stage"] == "reproduce"])
    order = {p: k for k, p in enumerate(dict.fromkeys(tr_rep["prof"]))}
    tr_rep["restart"] = tr_rep["prof"].map(order)
    rec_restarts = []
    for k, r in enumerate(fit["restarts"]):
        tk = tr_rep[tr_rep["restart"] == k]
        r = dict(r)
        r["n_fev"] = len(tk)
        if len(tk) > 10:
            last = tk["loss"].to_numpy()
            tail = last[int(0.9 * len(last)):]
            r["loss_drop_last10pct_evals"] = float(tail.max() - tail.min())
            r["loss_first_eval"] = float(last[0])
            r["n_evals_inner_unconverged_gt_thr"] = int((tk["inner_unconverged"] > max(1, 0.001 * n)).sum())
        rec_restarts.append(r)
    st = setup(link, Ytr, lam, n_knots)
    x0 = phi_of(link, lk0, st) if link == "sigmoid" else None
    if link == "ispline":   # recover theta of the best restart from its trace (the evaluated x with the best loss)
        best_k = int(np.nanargmin([r.get("loss", np.nan) for r in fit["restarts"]]))
        tk = tr_rep[tr_rep["restart"] == best_k]
        x0 = np.array(json.loads(tk.loc[tk["loss"].idxmin(), "phi"]))
    crit0 = {"scipy_success": fit["scipy_success"], "message": fit["message"], "max_abs_proj_grad": fit["max_abs_proj_grad"],
             "thr_proj_grad": 0.05 * max(1.0, fit["loss"] / n) * math.sqrt(n), "inner_unconverged_units": fit["inner_unconverged_units"],
             "thr_inner": max(1, 0.001 * n), "inner_max_grad": fit["inner_max_grad"], "converged": fit["converged"]}
    crit0["pg_ok"] = crit0["max_abs_proj_grad"] < crit0["thr_proj_grad"]
    crit0["inner_ok"] = crit0["inner_unconverged_units"] <= crit0["thr_inner"]
    rep["original"] = {"loss": fit["loss"], "data_loss": fit["data_loss"], "params": lk0.params(), "n_iter": fit["n_iter"],
                       "restart_loss_spread": fit["restart_loss_spread"], "seconds": fit["seconds"], "at_span_cap": fit["at_span_cap"],
                       "criterion": crit0, "restarts": rec_restarts, "x": x0.tolist()}
    print(f"[A] task{i} {link} split{split} {direction} fold{fold}: converged={fit['converged']} "
          f"success={fit['scipy_success']} ({fit['message']}) pg={fit['max_abs_proj_grad']:.3g}/{crit0['thr_proj_grad']:.3g} "
          f"inner_unconv={fit['inner_unconverged_units']}/{crit0['thr_inner']:.1f} loss={fit['loss']:.4f} "
          f"fev={[r['n_fev'] for r in rec_restarts]} sec={fit['seconds']:.0f}", flush=True)

    # ---- B: inner diagnostics at the original optimum
    STAGE[0] = "inner_diag"
    pB = ge._Profile(link, Ytr, W, lam, link0=st["link0"], cap=st["cap"])
    phi0 = torch.tensor(x0)
    latB = pB.inner(phi0)
    gB = unit_grad(pB, latB, phi0).numpy()
    with torch.no_grad():
        lossB = pB.unit_loss(latB, phi0).numpy()
        GB = pB.g(latB @ MIX.T, phi0).numpy()
    sB = StrictProfile(link, Ytr, W, lam, link0=st["link0"], cap=st["cap"])
    latS = sB.inner(phi0)
    with torch.no_grad():
        lossS = sB.unit_loss(latS, phi0).numpy()
        GS = sB.g(latS @ MIX.T, phi0).numpy()
    bad = gB > 1e-5
    Z = latB.numpy() @ MIX.numpy().T
    lkn = pB.link_np(phi0)
    if link == "sigmoid":
        span = lkn.U - lkn.L
        pos_ = (Ytr - lkn.L) / span
        frac_lo, frac_hi = (pos_ < 0.02).any(1), (pos_ > 0.98).any(1)
    else:
        frac_lo = (Ytr < lkn.y_lo).any(1)
        frac_hi = (Ytr > lkn.y_hi).any(1)

    def desc(m):
        if m.sum() == 0:
            return {"n": 0}
        return {"n": int(m.sum()), "grad_median": float(np.median(gB[m])), "grad_max": float(gB[m].max()),
                "zmax_abs_median": float(np.median(np.abs(Z[m]).max(1))), "frac_zmax_abs_gt20": float((np.abs(Z[m]).max(1) > 20).mean()),
                "frac_any_y_near_or_below_floor": float(frac_lo[m].mean()), "frac_any_y_near_or_above_ceiling": float(frac_hi[m].mean()),
                "unit_loss_median": float(np.median(lossB[m])),
                "loss_decrease_strict_sum": float((lossB[m] - lossS[m]).sum()), "loss_decrease_strict_max": float((lossB[m] - lossS[m]).max()),
                "eps_fit_change_strict_max": float(np.abs((GB[m] - GS[m]) @ C).max()),
                "eps_fit_change_strict_median": float(np.median(np.abs((GB[m] - GS[m]) @ C)))}
    rep["inner_diag"] = {"n_units": n, "n_grad_gt_1e-5": int(bad.sum()), "n_grad_gt_1e-7": int((gB > 1e-7).sum()),
                         "bad_units": desc(bad), "all_units": desc(np.ones(n, bool)),
                         "strict_inner_unconverged": sB.inner_unconverged, "strict_n_polished": sB.n_polished,
                         "strict_inner_max_grad": sB.inner_max_grad,
                         "total_loss_default_inner": float(lossB.sum()), "total_loss_strict_inner": float(lossS.sum())}
    print(f"[B] inner: {bad.sum()} units grad>1e-5 (default LM) -> {sB.inner_unconverged} after strict LM; "
          f"loss decrease {lossB.sum() - lossS.sum():.3g}; max eps change {np.abs((GB - GS) @ C).max():.3g}; "
          f"bad-unit desc {json.dumps(rep['inner_diag']['bad_units'])}", flush=True)

    # ---- C: retry
    STAGE[0] = "retry"
    runs = []

    def prof_new():
        return StrictProfile(link, Ytr, W, lam, link0=st["link0"], cap=st["cap"])

    def lbfgs(start, label, maxiter):
        p = prof_new()
        t0 = time.time()
        res = minimize(p.fun_grad, start, jac=True, method="L-BFGS-B", bounds=st["bounds"],
                       options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-7, "maxls": 50})   # = fit_link L-BFGS-B tolerances
        tot, grad = p.fun_grad(res.x)
        runs.append({"label": label, "method": "L-BFGS-B", "start": np.asarray(start).tolist(), "x": res.x.tolist(), "loss": tot,
                     "grad": grad.tolist(), "success": bool(res.success), "message": str(res.message), "nit": int(res.nit),
                     "nfev": int(res.nfev), "inner_unconverged": p.inner_unconverged, "inner_max_grad": p.inner_max_grad,
                     "seconds": time.time() - t0, "_lat": p.lat.clone()})
        print(f"[C] {label}: loss={tot:.6f} success={res.success} ({res.message}) nit={res.nit} nfev={res.nfev} "
              f"|grad|={np.abs(grad).max():.3g} inner_unconv={p.inner_unconverged} sec={time.time() - t0:.0f}", flush=True)
        return res.x

    mi = 3 if quick else 3000
    if link == "sigmoid":
        lbfgs(x0, "from original optimum", mi)
        for k, init in enumerate(st["inits"]):
            lbfgs(init, f"margin init {k}", mi)
        p = prof_new()
        t0 = time.time()
        rng_ = st["rngy"]
        res = minimize(lambda x: p.fun_grad(x)[0], x0, method="Nelder-Mead",
                       options={"xatol": 1e-6, "fatol": 1e-8, "maxfev": 20 if quick else 1500, "adaptive": False,
                                "initial_simplex": np.array([x0, x0 + [0.02 * rng_, 0], x0 + [0, 0.05]])})
        print(f"[C] Nelder-Mead from original optimum: loss={res.fun:.6f} success={res.success} nfev={res.nfev} "
              f"sec={time.time() - t0:.0f}", flush=True)
        lbfgs(res.x, "Nelder-Mead(1500) from original optimum -> L-BFGS-B", mi)
    else:
        rng = np.random.default_rng(SEED + fold)
        lbfgs(x0, "from original optimum", mi)
        lbfgs(np.full(st["link0"].nb, math.log(math.e - 1)), "default init", mi)
        lbfgs(math.log(math.e - 1) + rng.normal(0, 0.7, st["link0"].nb), "random init", mi)
    best = min(runs, key=lambda r: r["loss"])
    crit1 = criterion(link, np.array(best["x"]), np.array(best["grad"]), best["loss"], n, best["inner_unconverged"],
                      best["success"], st["bounds"])
    pbest = prof_new()
    lk1 = pbest.link_np(torch.tensor(best["x"]))
    if link == "ispline":
        Zt = best["_lat"].numpy() @ MIX.numpy().T
        sp = float(Zt.max() - Zt.min())
        lk1.zlo, lk1.zhi = float(Zt.min() - 0.05 * sp), float(Zt.max() + 0.05 * sp)
    loss0_strict = float(lossS.sum()) + (float(pB.penalty(phi0)) if link == "ispline" else 0.0)
    rep["retry"] = {"runs": [{k: v for k, v in r.items() if k != "_lat"} for r in runs], "best_label": best["label"],
                    "loss": best["loss"], "params": lk1.params(), "criterion": crit1,
                    "loss_original_x_strict_inner": loss0_strict,
                    "delta_loss_vs_original_strict": best["loss"] - loss0_strict,
                    "delta_loss_vs_original_reported": best["loss"] - fit["loss"],
                    "run_loss_spread": float(max(r["loss"] for r in runs) - min(r["loss"] for r in runs))}
    print(f"[C] best={best['label']} loss={best['loss']:.6f} (orig {fit['loss']:.6f}, orig x strict {loss0_strict:.6f}) "
          f"criterion={json.dumps(crit1)}", flush=True)

    # ---- D: stability
    STAGE[0] = "stability"
    if link == "sigmoid":
        xb = np.array(best["x"])
        h = np.array([5e-3, 5e-3])
        p = prof_new()
        f = lambda x: p.fun_grad(np.asarray(x, float))[0]
        f0 = f(xb)
        H = np.zeros((2, 2))
        for a in range(2):
            ea = np.eye(2)[a] * h[a]
            H[a, a] = (f(xb + ea) - 2 * f0 + f(xb - ea)) / h[a] ** 2
            for b in range(a + 1, 2):
                eb = np.eye(2)[b] * h[b]
                H[a, b] = H[b, a] = (f(xb + ea + eb) - f(xb + ea - eb) - f(xb - ea + eb) + f(xb - ea - eb)) / (4 * h[a] * h[b])
        cov_phi = 2 * np.linalg.inv(H)          # loss = sum of squared whitened residuals = -2 loglik (+const)

        def LU(x):
            Lt, Ut = ge._sig_forward(torch.tensor(x), st["cap"])
            return np.array([float(Lt), float(Ut)])
        Jm = np.zeros((2, 2))
        for a in range(2):
            ea = np.eye(2)[a] * 1e-6
            Jm[:, a] = (LU(xb + ea) - LU(xb - ea)) / 2e-6
        cov_LU = Jm @ cov_phi @ Jm.T
        se = np.sqrt(np.clip(np.diag(cov_LU), 0, None))
        dLU = np.array([lk1.L - lk0.L, lk1.U - lk0.U])
        rep["stability"] = {"hessian_phi": H.tolist(), "hessian_posdef": bool(np.all(np.linalg.eigvalsh(H) > 0)),
                            "se_L": float(se[0]), "se_U": float(se[1]), "delta_L": float(dLU[0]), "delta_U": float(dLU[1]),
                            "delta_over_se_L": float(dLU[0] / se[0]) if se[0] > 0 else None,
                            "delta_over_se_U": float(dLU[1] / se[1]) if se[1] > 0 else None,
                            "overdispersion_loss_over_df": float(best["loss"] / (4 * n - 3 * n - 2))}
    else:
        zg = np.linspace(min(lk0.zlo, lk1.zlo), max(lk0.zhi, lk1.zhi), 400)
        dg = lk1.g_np(zg) - lk0.g_np(zg)
        rep["stability"] = {"max_abs_g_diff": float(np.abs(dg).max()), "y_span": float(lk0.y_hi - lk0.y_lo),
                            "max_abs_g_diff_frac_span": float(np.abs(dg).max() / (lk0.y_hi - lk0.y_lo)),
                            "max_abs_c_diff": float(np.abs(np.array(lk1.c) - np.array(lk0.c)).max())}
    print(f"[D] {json.dumps({k: v for k, v in rep['stability'].items() if k != 'hessian_phi'})}", flush=True)

    # ---- E: held-out outputs
    STAGE[0] = "heldout"
    h_orig = ge.heldout_profile(lk0, Yte, Wte)                         # exactly what 14 computed
    h_orig_s = heldout_profile_strict(lk0, Yte, Wte)
    h_new_s = heldout_profile_strict(lk1, Yte, Wte)
    hl = ge.heldout_profile(ge.LinearLink(), Yte, Wte)
    inv0, inv1 = ge.heldout(lk0, Yte), ge.heldout(lk1, Yte)
    o = pd.DataFrame({"unit_id": d.loc[te, "unit_id"].to_numpy(), "cell_type": d.loc[te, "cell_type"].to_numpy(),
                      "locus_id": d.loc[te, "locus_id"].to_numpy(), "split": split, "direction": direction, "link": link, "fold": fold,
                      "eps_raw_fit": Yte @ C, "eps_raw_other": Yo[te] @ C,
                      "eps_g_orig": h_orig["eps_global_prof"], "eps_g_orig_strict": h_orig_s["eps_global_prof"],
                      "eps_g_new": h_new_s["eps_global_prof"], "eps_inv_orig": inv0["eps_global"], "eps_inv_new": inv1["eps_global"],
                      "prof_loss_orig": h_orig["loss"], "prof_loss_new": h_new_s["loss"], "prof_loss_lin": hl["loss"]})
    cmp = {"heldout_inner_unconverged_orig": int(h_orig["inner_unconverged"]),
           "heldout_inner_unconverged_strict_orig_g": int(h_orig_s["inner_unconverged"]),
           "heldout_inner_unconverged_strict_new_g": int(h_new_s["inner_unconverged"])}
    for a, b in [("eps_g_orig", "eps_g_orig_strict"), ("eps_g_orig", "eps_g_new"), ("eps_inv_orig", "eps_inv_new")]:
        diff = o[b] - o[a]
        cmp[f"{b}_vs_{a}"] = {"max_abs": float(diff.abs().max()), "rms": float(np.sqrt((diff ** 2).mean())),
                               "rms_rel_to_sd": float(np.sqrt((diff ** 2).mean()) / o[a].std()) if o[a].std() > 0 else None,
                               "corr": float(np.corrcoef(o[a], o[b])[0, 1]) if o[a].std() > 0 and o[b].std() > 0 else None}
    if not quick:   # stored 14 output for this fit
        s14 = pd.read_csv(m14.OUT / f"split{split}_{direction.replace('->', '')}_{link}.tsv.gz", sep="\t")
        s14 = s14[s14["fold"] == fold].reset_index(drop=True)
        assert (s14["unit_id"].to_numpy() == o["unit_id"].to_numpy()).all()
        o["eps_g_14stored"] = s14["eps_global_prof_fit"].to_numpy()
        cmp["reproduces_14_max_abs_diff"] = float((o["eps_g_14stored"] - o["eps_g_orig"]).abs().max())
    for col in ["eps_g_orig", "eps_g_orig_strict", "eps_g_new"]:
        cmp[f"corr_{col}_vs_eps_raw_other"] = float(np.corrcoef(o[col], o["eps_raw_other"])[0, 1])
    rep["heldout"] = cmp
    rep["seconds_total"] = time.time() - t_start
    print(f"[E] {json.dumps(cmp)}", flush=True)
    tag = f"task{i:03d}" + ("_quick" if quick else "")
    o.to_csv(OUT / f"{tag}.tsv.gz", sep="\t", index=False)
    pd.DataFrame(TRACE).drop(columns=["prof"]).to_csv(OUT / f"{tag}_trace.tsv.gz", sep="\t", index=False)
    json.dump(jsonable(rep), open(OUT / f"{tag}.json", "w"), indent=1, default=str)
    print(f"done task{i} in {time.time() - t_start:.0f}s", flush=True)


# ------------------------------------------------------------------ combine
def _share_stats(S):
    n, sF, sG, sO, sFO, sGO, sFF, sGG, sOO = S.T
    cFO, cGO = sFO / n - sF * sO / n ** 2, sGO / n - sG * sO / n ** 2
    return cFO, cGO / cFO


def combine():
    js = {int(p.split("task")[1][:3]): json.load(open(p)) for p in sorted(glob.glob(str(OUT / "task[0-9][0-9][0-9].json")))}
    missing = sorted(set(range(200)) - set(js))
    print(f"{len(js)} task jsons; missing: {missing}", flush=True)
    rows = []
    for i, r in js.items():
        r["split"], r["direction"], r["link"], r["fold"] = task_coords(i)     # 'link' key was dropped by jsonable in early runs
        c0, c1 = r["original"]["criterion"], r["retry"]["criterion"]
        st = r["stability"]
        row = {"task": i, "link": r["link"], "split": r["split"], "direction": r["direction"], "fold": r["fold"], "n_train": r["n_train"],
               "orig_converged": c0["converged"], "orig_scipy_success": c0["scipy_success"], "orig_message": c0["message"],
               "orig_pg_ok": c0["pg_ok"], "orig_inner_ok": c0["inner_ok"], "orig_max_abs_proj_grad": c0["max_abs_proj_grad"],
               "thr_proj_grad": c0["thr_proj_grad"], "orig_inner_unconverged": c0["inner_unconverged_units"], "thr_inner": c0["thr_inner"],
               "orig_fev": sum(x.get("n_fev", 0) for x in r["original"]["restarts"]),
               "orig_nit_best": r["original"]["n_iter"], "orig_loss": r["original"]["loss"],
               "inner_diag_n_bad": r["inner_diag"]["n_grad_gt_1e-5"], "inner_diag_bad_loss_drop": r["inner_diag"]["bad_units"].get("loss_decrease_strict_sum"),
               "inner_diag_bad_eps_change_max": r["inner_diag"]["bad_units"].get("eps_fit_change_strict_max"),
               "inner_diag_bad_frac_floor": r["inner_diag"]["bad_units"].get("frac_any_y_near_or_below_floor"),
               "inner_diag_bad_frac_z_gt20": r["inner_diag"]["bad_units"].get("frac_zmax_abs_gt20"),
               "strict_inner_unconverged_at_orig": r["inner_diag"]["strict_inner_unconverged"],
               "new_converged": c1["converged"], "new_scipy_success": c1["scipy_success"], "new_pg_ok": c1["pg_ok"], "new_inner_ok": c1["inner_ok"],
               "new_max_abs_proj_grad": c1["max_abs_proj_grad"], "new_inner_unconverged": c1["inner_unconverged_units"],
               "new_best_run": r["retry"]["best_label"], "new_loss": r["retry"]["loss"],
               "delta_loss_strict": r["retry"]["delta_loss_vs_original_strict"], "retry_run_loss_spread": r["retry"]["run_loss_spread"],
               "heldout_eps_rms_diff_new_vs_orig": r["heldout"]["eps_g_new_vs_eps_g_orig"]["rms"],
               "heldout_eps_max_abs_diff_new_vs_orig": r["heldout"]["eps_g_new_vs_eps_g_orig"]["max_abs"],
               "heldout_eps_corr_new_vs_orig": r["heldout"]["eps_g_new_vs_eps_g_orig"]["corr"],
               "heldout_eps_rms_diff_strictinner_vs_orig": r["heldout"]["eps_g_orig_strict_vs_eps_g_orig"]["rms"],
               "heldout_inner_unconverged_orig": r["heldout"]["heldout_inner_unconverged_orig"],
               "reproduces_14_max_abs_diff": r["heldout"].get("reproduces_14_max_abs_diff")}
        if r["link"] == "sigmoid":
            row |= {"L_orig": r["original"]["params"]["L"], "U_orig": r["original"]["params"]["U"], "L_new": r["retry"]["params"]["L"],
                    "U_new": r["retry"]["params"]["U"], "se_L": st["se_L"], "se_U": st["se_U"], "dL_over_se": st["delta_over_se_L"],
                    "dU_over_se": st["delta_over_se_U"], "hessian_posdef": st["hessian_posdef"]}
        else:
            row |= {"max_abs_g_diff_frac_span": st["max_abs_g_diff_frac_span"], "max_abs_c_diff": st["max_abs_c_diff"]}
        rows.append(row)
    t = pd.DataFrame(rows).sort_values("task")
    t.to_csv(OUT / "convergence_by_fit.tsv", sep="\t", index=False)
    t["fail_reason"] = np.select([t.orig_converged, ~t.orig_scipy_success & ~t.orig_inner_ok, ~t.orig_scipy_success, ~t.orig_inner_ok,
                                  ~t.orig_pg_ok], ["converged", "outer+inner", "outer only", "inner only", "gradient only"], "other")
    summ = t.groupby("link").agg(n=("task", "size"), orig_converged=("orig_converged", "sum"), new_converged=("new_converged", "sum"),
                                 orig_outer_fail=("orig_scipy_success", lambda x: int((~x).sum())),
                                 orig_inner_fail=("orig_inner_ok", lambda x: int((~x).sum())),
                                 orig_pg_fail=("orig_pg_ok", lambda x: int((~x).sum())),
                                 delta_loss_min=("delta_loss_strict", "min"), delta_loss_median=("delta_loss_strict", "median"),
                                 heldout_eps_rms_diff_max=("heldout_eps_rms_diff_new_vs_orig", "max"),
                                 heldout_eps_corr_min=("heldout_eps_corr_new_vs_orig", "min"),
                                 reproduces_14_max=("reproduces_14_max_abs_diff", "max")).reset_index()
    summ.to_csv(OUT / "convergence_summary.tsv", sep="\t", index=False)
    print(summ.T.to_string(), flush=True)
    print(t.groupby(["link", "fail_reason"]).size().to_string(), flush=True)
    print(t.groupby("link")["orig_message"].value_counts().to_string(), flush=True)

    # ---- reproducible shares
    u = pd.concat([pd.read_csv(p, sep="\t") for p in sorted(glob.glob(str(OUT / "task[0-9][0-9][0-9].tsv.gz")))], ignore_index=True)
    u = u.merge(t[["split", "direction", "link", "fold", "orig_converged", "new_converged"]], on=["split", "direction", "link", "fold"])
    d, rh, pos, covh = m14.load_halves()
    se = pd.Series(np.sqrt(np.einsum("i,kij,j->k", C, covh, C)), index=d["unit_id"])
    keyidx = pd.Series(np.arange(len(rh["keys"])), index=rh["keys"])
    y00 = np.full(len(u), np.nan)
    for (s, dr), idx in u.groupby(["split", "direction"]).groups.items():
        half = rh["A"][s] if dr == "A->B" else rh["B"][s]
        y00[np.asarray(idx)] = half[0, keyidx.loc[u.loc[idx, "unit_id"]].to_numpy()]
    u["y00_fit"] = y00
    u["z_fit"] = u["eps_raw_fit"] / se.loc[u["unit_id"]].to_numpy()
    versions = {"14 stored (original g, original held-out inner)": "eps_g_14stored",
                "original g, strict held-out inner": "eps_g_orig_strict",
                "retried g, strict held-out inner": "eps_g_new",
                "inversion, original g": "eps_inv_orig", "inversion, retried g": "eps_inv_new"}
    rng = np.random.default_rng(SEED)
    res = []
    for link, g in u.groupby("link"):
        g = g.reset_index(drop=True)
        strata = m14._strata(g)
        subsets = {"all fits": np.ones(len(g), bool), "fits converged originally": g["orig_converged"].to_numpy(bool),
                   "fits NOT converged originally": ~g["orig_converged"].to_numpy(bool),
                   "fits converged after retry": g["new_converged"].to_numpy(bool)}
        for sname, sm in subsets.items():
            for name, m in strata.items():
                gm = g[m & sm]
                if len(gm) < 50 or gm["split"].nunique() < 1:
                    continue
                loci, inv = np.unique(gm["locus_id"].to_numpy(), return_inverse=True)
                wts = np.stack([np.bincount(rng.integers(0, len(loci), len(loci)), minlength=len(loci)) for _ in range(1000)])
                eF, eO = gm["eps_raw_fit"].to_numpy(), gm["eps_raw_other"].to_numpy()
                bs_ref = None
                for vname, col in versions.items():
                    eG = gm[col].to_numpy()
                    cols = [np.ones_like(eF), eF, eG, eO, eF * eO, eG * eO, eF * eF, eG * eG, eO * eO]
                    S = np.stack([np.bincount(inv, c, len(loci)) for c in cols], 1)
                    cfo, sh = _share_stats(S.sum(0)[None])
                    _, bs = _share_stats(wts @ S)
                    if bs_ref is None:
                        bs_ref, sh_ref = bs, sh[0]
                    dlo, dhi = np.nanpercentile(bs - bs_ref, [2.5, 97.5])
                    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                    res.append({"link": link, "subset": sname, "stratum": name, "version": vname, "n_unit_splits": len(gm),
                                "n_fits": gm[["split", "direction", "fold"]].drop_duplicates().shape[0], "n_loci": len(loci),
                                "cov_epsF_epsO": float(cfo[0]), "share_g": float(sh[0]), "share_g_lo": lo, "share_g_hi": hi,
                                "diff_vs_14stored": float(sh[0] - sh_ref), "diff_lo": dlo, "diff_hi": dhi})
    r = pd.DataFrame(res)
    r.to_csv(OUT / "reproducible_share_audit.tsv", sep="\t", index=False)
    show = r[r["stratum"].isin(["all units", "|z_F| > 1.96 and |eps_F| > 0.25"])]
    print(show[["link", "subset", "stratum", "version", "n_fits", "share_g", "share_g_lo", "share_g_hi", "diff_vs_14stored", "diff_lo",
                "diff_hi"]].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    combine() if a.combine else run(a.task, a.quick)
