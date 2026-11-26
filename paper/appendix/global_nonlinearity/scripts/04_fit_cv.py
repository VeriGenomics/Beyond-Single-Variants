#!/usr/bin/env python3
"""Stage 2: outer 5-fold locus-grouped cross-validation of the global-epistasis model.

One call = one (table, weighting, outer fold). For each scope (shared g; per-cell-type g for Siraj) and link
(linear / sigmoid / ispline) g is fitted on training units only, frozen, and applied to held-out units:
  yhat11 = g(g^-1(y10) + g^-1(y01) - g^-1(y00)); eps_global = yhat11 - (y10 + y01 - y00); eps_residual = y11 - yhat11;
  eps_latent = g^-1(y11) - g^-1(y10) - g^-1(y01) + g^-1(y00).
I-spline complexity (interior knots x smoothness penalty) is chosen by inner locus-grouped CV on the training units only
(criterion: inner held-out MSE of y11). Held-out y11 never enters any fit or selection.
Usage: 04_fit_cv.py --table siraj_anchored --weighting gls --fold 0   (or --task i to index the job grid)
Output: results/cv/<table>/<weighting>/fold<k>.tsv.gz (+ .json diagnostics)
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd

import lib_ge as ge
from lib_io import CFG, RES, SEED, assign_folds

TABLES = ["siraj_anchored", "siraj_log2fc", "abell_anchored", "abell_anchored_sumcoded"]
WEIGHTINGS = ["gls", "unweighted"]
GRID = list(itertools.product([3, 5], [1e-3, 1e-2, 1e-1, 1.0]))     # (interior knots, lambda)
DELTAS = [1e-4, 1e-3, 1e-2]


def load_table(name):
    d = pd.read_csv(RES / "stage1" / f"{name}.tsv.gz", sep="\t", low_memory=False)
    nz = np.load(RES / "stage1" / f"noise_{name}.npz")
    assert (nz["keys"] == d["unit_id"].astype(str).to_numpy()).all()
    return d, nz["cov"]


def W_for(cov, weighting):
    if weighting == "gls":
        return ge.whitening(cov, len(cov))
    iso = float(np.median(np.sqrt(np.einsum("kii->ki", cov))))
    return ge.whitening(None, len(cov), iso)


def fit_spline_inner(Y, cov, loci, weighting, seed):
    inner = assign_folds(loci, CFG["cv"]["n_inner"], seed)
    scores = []
    for kn, lam in GRID:
        se = []
        for f in range(CFG["cv"]["n_inner"]):
            tr, va = inner != f, inner == f
            fit = ge.fit_link("ispline", Y[tr], W_for(cov[tr], weighting), lam=lam, n_knots=kn, n_restarts=1, seed=seed)
            h = ge.heldout(fit["link"], Y[va])
            se.append(h["eps_residual"] ** 2)
        scores.append({"n_knots": kn, "lam": lam, "inner_mse": float(np.concatenate(se).mean())})
    sc = pd.DataFrame(scores)
    b = sc.loc[sc["inner_mse"].idxmin()]
    fit = ge.fit_link("ispline", Y, W_for(cov, weighting), lam=float(b["lam"]), n_knots=int(b["n_knots"]), n_restarts=3, seed=seed)
    return fit, sc


def summarise_fit(fit):
    keep = ["loss", "data_loss", "n_iter", "converged", "restart_loss_spread", "seconds", "at_span_cap", "max_abs_proj_grad",
            "inner_max_grad", "inner_unconverged_units"]
    out = {k: fit.get(k) for k in keep if k in fit}
    out["params"] = fit["link"].params()
    out["restarts"] = [{k: v for k, v in r.items() if k != "params"} | {"params": r.get("params")} for r in fit.get("restarts", [])]
    return out


def run(table, weighting, fold):
    d, cov = load_table(table)
    Y = d[["y00", "y10", "y01", "y11"]].to_numpy(float)
    test = (d["outer_fold"] == fold).to_numpy()
    scopes = [("shared", None)]
    if table.startswith("siraj"):
        scopes += [("percell", ct) for ct in sorted(d["cell_type"].unique())]
    rows, diag = [], {"table": table, "weighting": weighting, "fold": fold, "fits": []}
    for scope, ct in scopes:
        sub = np.ones(len(d), bool) if ct is None else (d["cell_type"] == ct).to_numpy()
        tr, te = sub & ~test, sub & test
        if te.sum() == 0:
            continue
        for link in ["linear", "sigmoid", "ispline"]:
            seed = SEED + 1000 * fold + hash((scope, ct, link)) % 997
            inner_scores = None
            if link == "ispline":
                fit, inner_scores = fit_spline_inner(Y[tr], cov[tr], d.loc[tr, "locus_id"].to_numpy(), weighting, seed)
            else:
                fit = ge.fit_link(link, Y[tr], W_for(cov[tr], weighting), n_restarts=4, seed=seed)
            h = ge.heldout(fit["link"], Y[te], 1e-3)
            o = pd.DataFrame({"unit_id": d.loc[te, "unit_id"].to_numpy(), "table": table, "weighting": weighting,
                              "scope": scope, "scope_cell": ct or "all", "link": link, "fold": fold})
            for k in ["yhat11_global", "yhat11_add", "eps_raw", "eps_global", "eps_residual", "eps_latent", "n_clipped",
                      "clipped_any3", "clipped_11"]:
                o[k] = h[k]
            if link == "sigmoid":
                o["dist_to_bound_frac"] = h["dist_to_bound_frac"]
                for dl in DELTAS:
                    hd = ge.heldout(fit["link"], Y[te], dl)
                    o[f"eps_residual_delta{dl:g}"] = hd["eps_residual"]
                    o[f"eps_latent_delta{dl:g}"] = hd["eps_latent"]
                    o[f"n_clipped_delta{dl:g}"] = hd["n_clipped"]
            rows.append(o)
            rec = {"scope": scope, "cell": ct or "all", "link": link, "n_train": int(tr.sum()), "n_test": int(te.sum()),
                   "train_y_range": [float(np.nanmin(Y[tr])), float(np.nanmax(Y[tr]))]} | summarise_fit(fit)
            if inner_scores is not None:
                rec["inner_cv"] = inner_scores.to_dict(orient="records")
            diag["fits"].append(rec)
            print(f"{table} {weighting} fold{fold} {scope}/{ct or 'all'} {link}: n_tr={tr.sum()} loss={fit['loss']:.1f} "
                  f"conv={fit['converged']} sec={fit['seconds']:.1f} params={json.dumps(fit['link'].params(), default=float)[:160]}",
                  flush=True)
    out = RES / "cv" / table / weighting
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(out / f"fold{fold}.tsv.gz", sep="\t", index=False)
    json.dump(diag, open(out / f"fold{fold}.json", "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table")
    ap.add_argument("--weighting")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--task", type=int, help="index into tables x weightings x folds")
    a = ap.parse_args()
    if a.task is not None:
        grid = list(itertools.product(TABLES, WEIGHTINGS, range(CFG["cv"]["n_outer"])))
        a.table, a.weighting, a.fold = grid[a.task]
    run(a.table, a.weighting, a.fold)


if __name__ == "__main__":
    main()
