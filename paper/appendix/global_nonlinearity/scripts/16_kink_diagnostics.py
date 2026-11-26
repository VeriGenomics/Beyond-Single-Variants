#!/usr/bin/env python3
"""Follow-up to 15_convergence_audit.py: is the retried optimum a true (local) minimum when the gradient criterion fails,
and how much do near-optimal optimiser end points move the held-out global component?

Per task (needs results/convergence_audit/task{i}.json), on the strict-inner profiled objective f(phi):
  1  directional finite differences along -grad at steps 1e-8..1e-2 (smooth f => slope ~ -|grad| at small steps);
  2  ring / sphere scan: f(x* + r u) - f(x*) for many unit directions u and r in {1e-6..1e-2}; no decrease anywhere is a
     direct certificate that x* is a local minimum irrespective of the envelope gradient;
  3  per-unit jump analysis for a step of 1e-4 along -grad: actual change of each unit's profiled loss vs. the change
     predicted by its partial derivative at fixed latent values; units with large discrepancies have an inner solution that
     moves discontinuously with phi (they make f non-smooth and the envelope gradient one-sided);
  4  end-point spread: every retry end point of 15 (all starts/optimisers): delta loss vs best, parameter change in SE units
     (sigmoid), held-out eps_global_prof under the strict inner; per-unit eps for every end point is written so that the
     reproducible share can be recomputed under the worst near-optimal end point (--combine).
Usage: 16_kink_diagnostics.py --task i ; 16_kink_diagnostics.py --combine
"""
from __future__ import annotations

import argparse
import glob
import importlib
import json
import time

import numpy as np
import pandas as pd
import torch

import lib_ge as ge
from lib_io import SEED

m15 = importlib.import_module("15_convergence_audit")
m14 = m15.m14
OUT = m15.OUT / "kink"
OUT.mkdir(parents=True, exist_ok=True)
C, MIX = m15.C, ge.MIX


def run(i):
    t0 = time.time()
    rep15 = json.load(open(m15.OUT / f"task{i:03d}.json"))
    split, direction, link, fold = m15.task_coords(i)
    d, rh, pos, covh = m14.load_halves()
    A, Bh = rh["A"][split][:, pos].T, rh["B"][split][:, pos].T
    Yf = A if direction == "A->B" else Bh
    ok = np.isfinite(A).all(1) & np.isfinite(Bh).all(1)
    folds = d["outer_fold"].to_numpy()
    tr, te = ok & (folds != fold), ok & (folds == fold)
    W, Wte = ge.whitening(covh[tr], tr.sum()), ge.whitening(covh[te], te.sum())
    Ytr, Yte = Yf[tr], Yf[te]
    lam, n_knots = (1e-2, 5) if link == "ispline" else (0.0, 4)
    st = m15.setup(link, Ytr, lam, n_knots)
    prof = m15.StrictProfile(link, Ytr, W, lam, link0=st["link0"], cap=st["cap"])
    f = lambda x: prof.fun_grad(np.asarray(x, float))
    xs = np.array(rep15["retry"]["runs"][[r["label"] for r in rep15["retry"]["runs"]].index(rep15["retry"]["best_label"])]["x"])
    f0, g0 = f(xs)
    lat0 = prof.lat.clone()
    gn = np.linalg.norm(g0)
    u = -g0 / gn
    rep = {"task": i, "link": link, "split": split, "direction": direction, "fold": fold, "loss": f0, "grad": g0.tolist(), "grad_norm": gn}

    # 1 directional finite differences
    steps = 10.0 ** np.arange(-8, -1.5, 0.5)
    dd = []
    for t in steps:
        ft = f(xs + t * u)[0]
        dd.append({"step": float(t), "delta_f": ft - f0, "fd_slope": (ft - f0) / t})
    rep["directional"] = {"envelope_slope": -gn, "scan": dd}

    # 2 ring / sphere scan
    rng = np.random.default_rng(SEED + i)
    k = len(xs)
    if k == 2:
        ang = np.linspace(0, 2 * np.pi, 33)[:-1]
        dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
    else:
        dirs = np.concatenate([np.eye(k), -np.eye(k), rng.normal(size=(32, k))])
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    ring = []
    for r in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:
        vals = np.array([f(xs + r * dv)[0] - f0 for dv in dirs])
        ring.append({"radius": r, "min_delta_f": float(vals.min()), "n_decrease": int((vals < 0).sum()), "n_dirs": len(dirs),
                     "median_delta_f": float(np.median(vals))})
    rep["ring"] = ring

    # 3 per-unit jump analysis, step 1e-4 along -grad
    h = 1e-4
    phi0, phi1 = torch.tensor(xs), torch.tensor(xs + h * u)
    with torch.no_grad():
        l0 = prof.unit_loss(lat0, phi0).numpy()
        pred = prof.unit_loss(lat0, phi1).numpy() - l0          # partial (latent fixed) change = envelope prediction
    f(xs + h * u)
    lat1 = prof.lat.clone()
    with torch.no_grad():
        act = prof.unit_loss(lat1, phi1).numpy() - l0
    disc = act - pred
    dz = np.abs((lat1 - lat0).numpy() @ MIX.numpy().T).max(1)
    lk = prof.link_np(phi0)
    if link == "sigmoid":
        pos_ = (Ytr - lk.L) / (lk.U - lk.L)
        near_floor = (pos_ < 0.02).any(1)
    else:
        near_floor = (Ytr < lk.y_lo).any(1)
    big = np.abs(disc) > 1e-6
    order = np.argsort(-np.abs(disc))[:20]
    rep["jumps"] = {"step": h, "sum_actual": float(act.sum()), "sum_predicted": float(pred.sum()), "sum_discrepancy": float(disc.sum()),
                    "n_units_abs_disc_gt_1e-6": int(big.sum()), "n_units_abs_disc_gt_1e-4": int((np.abs(disc) > 1e-4).sum()),
                    "frac_big_near_floor": float(near_floor[big].mean()) if big.any() else None,
                    "frac_all_near_floor": float(near_floor.mean()),
                    "median_latent_jump_big": float(np.median(dz[big])) if big.any() else None,
                    "median_latent_jump_all": float(np.median(dz)),
                    "top_units": [{"disc": float(disc[j]), "pred": float(pred[j]), "act": float(act[j]), "latent_jump": float(dz[j]),
                                   "y": Ytr[j].round(3).tolist(), "z0": (lat0[j] @ MIX.T).numpy().round(3).tolist(),
                                   "z1": (lat1[j] @ MIX.T).numpy().round(3).tolist()} for j in order]}

    # 4 end-point spread
    hes = rep15["stability"]
    eps_cols, runs = {}, []
    for k_, r in enumerate(rep15["retry"]["runs"]):
        lk_r = prof.link_np(torch.tensor(r["x"]))
        hr = m15.heldout_profile_strict(lk_r, Yte, Wte)
        eps_cols[f"run{k_}"] = hr["eps_global_prof"]
        rr = {"run": k_, "label": r["label"], "loss": r["loss"], "delta_loss": r["loss"] - f0, "grad_max": float(np.abs(r["grad"]).max()),
              "params": lk_r.params()}
        if link == "sigmoid":
            rr |= {"dL_over_se": (lk_r.L - lk.L) / hes["se_L"], "dU_over_se": (lk_r.U - lk.U) / hes["se_U"]}
        runs.append(rr)
    E = pd.DataFrame(eps_cols)
    best_col = f"run{[r['label'] for r in rep15['retry']['runs']].index(rep15['retry']['best_label'])}"
    for rr in runs:
        dlt = E[f"run{rr['run']}"] - E[best_col]
        rr |= {"heldout_eps_rms_diff": float(np.sqrt((dlt ** 2).mean())), "heldout_eps_max_abs_diff": float(dlt.abs().max()),
               "heldout_eps_rms_rel_sd": float(np.sqrt((dlt ** 2).mean()) / E[best_col].std())}
    rep["endpoints"] = runs
    E.insert(0, "unit_id", d.loc[te, "unit_id"].to_numpy())
    E.to_csv(OUT / f"task{i:03d}_endpoints_eps.tsv.gz", sep="\t", index=False)
    rep["seconds"] = time.time() - t0
    json.dump(rep, open(OUT / f"task{i:03d}.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("jumps", "endpoints", "directional")}, default=float)[:1500])
    print("directional", [(x["step"], round(x["fd_slope"], 3)) for x in dd], "envelope", -gn)
    print("jumps", json.dumps({k: v for k, v in rep["jumps"].items() if k != "top_units"}))
    for rr in runs:
        print("endpoint", json.dumps({k: v for k, v in rr.items() if k != "params"}, default=float))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def combine():
    js = {int(p.split("task")[-1][:3]): json.load(open(p)) for p in sorted(glob.glob(str(OUT / "task[0-9][0-9][0-9].json")))}
    rows = []
    for i, r in js.items():
        ring = pd.DataFrame(r["ring"])
        dd = pd.DataFrame(r["directional"]["scan"])
        near = [e for e in r["endpoints"] if e["delta_loss"] <= 1.0]
        rows.append({"task": i, "link": r["link"], "grad_norm": r["grad_norm"],
                     "ring_min_delta_f": ring["min_delta_f"].min(), "ring_n_decrease": int(ring["n_decrease"].sum()),
                     "ring_min_delta_f_r1e-6": ring.loc[ring.radius == 1e-6, "min_delta_f"].item(),
                     "ring_min_delta_f_r1e-4": ring.loc[ring.radius == 1e-4, "min_delta_f"].item(),
                     "fd_slope_step1e-6": dd.loc[np.isclose(dd.step, 1e-6), "fd_slope"].item(),
                     "fd_slope_step1e-3": dd.loc[np.isclose(dd.step, 1e-3), "fd_slope"].item(),
                     "jump_units_gt1e-6": r["jumps"]["n_units_abs_disc_gt_1e-6"], "jump_sum_disc": r["jumps"]["sum_discrepancy"],
                     "jump_sum_pred": r["jumps"]["sum_predicted"], "jump_frac_near_floor": r["jumps"]["frac_big_near_floor"],
                     "all_frac_near_floor": r["jumps"]["frac_all_near_floor"],
                     "n_endpoints": len(r["endpoints"]), "n_endpoints_dloss_le1": len(near),
                     "max_param_se_dloss_le1": max([max(abs(e.get("dL_over_se", 0)), abs(e.get("dU_over_se", 0))) for e in near], default=np.nan),
                     "max_heldout_eps_rms_rel_sd_dloss_le1": max([e["heldout_eps_rms_rel_sd"] for e in near], default=np.nan),
                     "worst_endpoint_dloss_le1": max(near, key=lambda e: e["heldout_eps_rms_diff"])["run"] if near else None})
    t = pd.DataFrame(rows).sort_values("task")
    t.to_csv(OUT / "kink_summary_by_fit.tsv", sep="\t", index=False)
    print(t.groupby("link").describe().T.to_string())

    # reproducible share under the worst near-optimal end point of each fit (delta loss <= 1 vs best)
    u = pd.concat([pd.read_csv(p, sep="\t") for p in sorted(glob.glob(str(m15.OUT / "task[0-9][0-9][0-9].tsv.gz")))], ignore_index=True)
    alt = []
    for i, r in js.items():
        e = pd.read_csv(OUT / f"task{i:03d}_endpoints_eps.tsv.gz", sep="\t")
        w = t.loc[t.task == i, "worst_endpoint_dloss_le1"].item()
        split, direction, link, fold = m15.task_coords(i)
        alt.append(pd.DataFrame({"unit_id": e["unit_id"], "split": split, "direction": direction, "link": link, "fold": fold,
                                 "eps_g_worst_near": e[f"run{int(w)}"]}))
    alt = pd.concat(alt)
    key = ["split", "direction", "link", "fold"]
    u["_k"] = u.groupby(key + ["unit_id"]).cumcount()
    alt["_k"] = alt.groupby(key + ["unit_id"]).cumcount()
    u = u.merge(alt, on=key + ["unit_id", "_k"], how="inner")
    d, rh, pos, covh = m14.load_halves()
    se = pd.Series(np.sqrt(np.einsum("i,kij,j->k", C, covh, C)), index=d["unit_id"])
    keyidx = pd.Series(np.arange(len(rh["keys"])), index=rh["keys"])
    y00 = np.full(len(u), np.nan)
    for (s, dr), idx in u.groupby(["split", "direction"]).groups.items():
        half = rh["A"][s] if dr == "A->B" else rh["B"][s]
        y00[np.asarray(idx)] = half[0, keyidx.loc[u.loc[idx, "unit_id"]].to_numpy()]
    u["y00_fit"] = y00
    u["z_fit"] = u["eps_raw_fit"] / se.loc[u["unit_id"]].to_numpy()
    rng = np.random.default_rng(SEED)
    res = []
    for link, g in u.groupby("link"):
        g = g.reset_index(drop=True)
        for name, m in m14._strata(g).items():
            gm = g[m]
            loci, inv = np.unique(gm["locus_id"].to_numpy(), return_inverse=True)
            wts = np.stack([np.bincount(rng.integers(0, len(loci), len(loci)), minlength=len(loci)) for _ in range(1000)])
            eF, eO = gm["eps_raw_fit"].to_numpy(), gm["eps_raw_other"].to_numpy()
            bs_ref = None
            for vname, col in [("14 stored", "eps_g_14stored"), ("retried best", "eps_g_new"), ("worst near-optimal end point", "eps_g_worst_near")]:
                eG = gm[col].to_numpy()
                cols = [np.ones_like(eF), eF, eG, eO, eF * eO, eG * eO, eF * eF, eG * eG, eO * eO]
                S = np.stack([np.bincount(inv, c, len(loci)) for c in cols], 1)
                _, sh = m15._share_stats(S.sum(0)[None])
                _, bs = m15._share_stats(wts @ S)
                if bs_ref is None:
                    bs_ref = bs
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                dlo, dhi = np.nanpercentile(bs - bs_ref, [2.5, 97.5])
                res.append({"link": link, "stratum": name, "version": vname, "n_unit_splits": len(gm), "share_g": float(sh[0]),
                            "share_g_lo": lo, "share_g_hi": hi, "diff_vs_14stored": np.nan,
                            "diff_lo": dlo, "diff_hi": dhi})
            ref = [x for x in res if x["link"] == link and x["stratum"] == name and x["version"] == "14 stored"][0]["share_g"]
            for x in res[-3:]:
                x["diff_vs_14stored"] = x["share_g"] - ref
    r = pd.DataFrame(res)
    r.to_csv(OUT / "reproducible_share_endpoint_sensitivity.tsv", sep="\t", index=False)
    print(r[r.stratum.isin(["all units", "|z_F| > 1.96 and |eps_F| > 0.25"])].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int)
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    combine() if a.combine else run(a.task)
