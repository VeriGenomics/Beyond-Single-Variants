#!/usr/bin/env python3
"""Stage 3: uncertainty of cross-fitted residual epistasis and noise-aware significance.

Step 1 (--fold k, array over outer folds): for held-out units of fold k, with the fold's frozen g (refitted here identically):
  * measurement SE: parametric bootstrap y* ~ N(y, Sigma_i) (noise model, 300 draws) through eps_residual(y*) and eps_latent(y*)
  * g uncertainty: B_G locus-bootstrap resamples of the fold's TRAINING units -> refit g -> eps_residual of the held-out units
  SE_total^2 = SE_meas^2 + Var_g. Raw eps SE = sqrt(c' Sigma c) (= Siraj int_log2Skew_meta_SE for anchored).
  Profile residual (added): eps_raw - eps_global_prof (13_heldout_profile.py definition), same two SE components.
Step 2 (--combine): z = eps / SE, two-sided p, BH across all units. Matched Siraj-like rule applied IDENTICALLY to raw and residual:
  positive = BH q < 0.05 AND |eps| > 0.25 AND n_oligo > 1 AND any active haplotype (Siraj's own effect-size/activity/oligo
  conditions; Siraj's exact four-route window/cell-type meta-analysis cannot be re-run on residuals).
  Compares with Siraj's official unit labels and T3 pair labels; writes corrected labels for 09_benchmark.py.
Usage: 07_significance.py --table siraj_anchored --scope shared --link sigmoid --fold 0 ; then --combine
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

import lib_ge as ge
from lib_io import RES, SEED

OUT = RES / "significance"
OUT.mkdir(parents=True, exist_ok=True)
C = np.array([1., -1., -1., 1.])
B_MEAS, B_G = 300, 20


def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def fit_g(link, Y, cov, inner_cfg, seed):
    W = ge.whitening(cov, len(Y))
    if link == "ispline":
        return ge.fit_link("ispline", Y, W, lam=inner_cfg["lam"], n_knots=inner_cfg["n_knots"], n_restarts=1, seed=seed)["link"]
    return ge.fit_link(link, Y, W, n_restarts=4 if link == "sigmoid" else 1, seed=seed)["link"]


def run_fold(table, scope, link, fold):
    d = pd.read_csv(RES / "stage1" / f"{table}.tsv.gz", sep="\t", low_memory=False)
    cov = np.load(RES / "stage1" / f"noise_{table}.npz")["cov"]
    Y = d[["y00", "y10", "y01", "y11"]].to_numpy()
    diag = json.load(open(RES / "cv" / table / "gls" / f"fold{fold}.json"))
    rng = np.random.default_rng(SEED + 31 * fold)
    test_all = (d["outer_fold"] == fold).to_numpy()
    cells = [None] if scope == "shared" else sorted(d["cell_type"].unique())
    res = []
    for ct in cells:
        sub = np.ones(len(d), bool) if ct is None else (d["cell_type"] == ct).to_numpy()
        tr, te = sub & ~test_all, sub & test_all
        fr = [f for f in diag["fits"] if f["scope"] == scope and f["cell"] == (ct or "all") and f["link"] == link][0]
        g0 = ge.link_from_params(link, fr["params"])
        cfg = {"lam": 0.0, "n_knots": 4}
        if link == "ispline":
            sc = pd.DataFrame(fr["inner_cv"])
            b = sc.loc[sc["inner_mse"].idxmin()]
            cfg = {"lam": float(b["lam"]), "n_knots": int(b["n_knots"])}
        h0 = ge.heldout(g0, Y[te])
        W_te = ge.whitening(cov[te], te.sum())
        p0 = ge.heldout_profile(g0, Y[te], W_te)
        Lc = np.linalg.cholesky(cov[te] + 1e-10 * np.eye(4))
        er, el, ep = [], [], []
        for _ in range(B_MEAS):
            Yb = Y[te] + np.einsum("nij,nj->ni", Lc, rng.standard_normal((te.sum(), 4)))
            hb = ge.heldout(g0, Yb)
            er.append(hb["eps_residual"])
            el.append(hb["eps_latent"])
            ep.append(Yb @ C - ge.heldout_profile(g0, Yb, W_te)["eps_global_prof"])
        er, el, ep = np.array(er), np.array(el), np.array(ep)
        # g uncertainty: locus bootstrap of training units
        loci = d.loc[tr, "locus_id"].to_numpy()
        lu = np.unique(loci)
        idx_tr = np.flatnonzero(tr)
        gres, glat, gprof = [], [], []
        for bgi in range(B_G if link != "linear" else 0):
            pick = rng.choice(lu, len(lu), replace=True)
            rows = np.concatenate([idx_tr[loci == L] for L in pick])
            gb = fit_g(link, Y[rows], cov[rows], cfg, SEED + bgi)
            hb = ge.heldout(gb, Y[te])
            gres.append(hb["eps_residual"])
            glat.append(hb["eps_latent"])
            gprof.append(Y[te] @ C - ge.heldout_profile(gb, Y[te], W_te)["eps_global_prof"])
        o = pd.DataFrame({"unit_id": d.loc[te, "unit_id"].to_numpy(), "fold": fold, "scope_cell": ct or "all",
                          "eps_raw": h0["eps_raw"], "eps_global": h0["eps_global"], "eps_residual": h0["eps_residual"],
                          "eps_latent": h0["eps_latent"], "n_clipped": h0["n_clipped"],
                          "se_raw": np.sqrt(np.einsum("i,kij,j->k", C, cov[te], C)),
                          "se_residual_meas": er.std(0), "se_latent_meas": el.std(0),
                          "sd_residual_g": np.array(gres).std(0) if gres else 0.0,
                          "sd_latent_g": np.array(glat).std(0) if glat else 0.0,
                          "eps_residual_prof": Y[te] @ C - p0["eps_global_prof"], "se_residual_prof_meas": ep.std(0),
                          "sd_residual_prof_g": np.array(gprof).std(0) if gprof else 0.0})
        res.append(o)
        print(f"{table} {scope} {link} fold{fold} {ct or 'all'}: n={te.sum()} median SE meas={o.se_residual_meas.median():.3f} "
              f"g={np.median(o.sd_residual_g):.4f} raw={o.se_raw.median():.3f}", flush=True)
    pd.concat(res).to_csv(OUT / f"units_{table}_{scope}_{link}_fold{fold}.tsv.gz", sep="\t", index=False)


def combine(table, scope, link):
    parts = [pd.read_csv(OUT / f"units_{table}_{scope}_{link}_fold{f}.tsv.gz", sep="\t") for f in range(5)]
    u = pd.concat(parts, ignore_index=True)
    d = pd.read_csv(RES / "stage1" / f"{table}.tsv.gz", sep="\t", low_memory=False)
    u = u.merge(d.drop(columns=[c for c in ["eps_raw"] if c in d]), on="unit_id", how="left", validate="one_to_one")
    u["se_residual"] = np.sqrt(u["se_residual_meas"] ** 2 + u["sd_residual_g"] ** 2)
    u["se_residual_prof"] = np.sqrt(u["se_residual_prof_meas"] ** 2 + u["sd_residual_prof_g"] ** 2)
    u["se_latent"] = np.sqrt(u["se_latent_meas"] ** 2 + u["sd_latent_g"] ** 2)
    is_siraj = table.startswith("siraj")
    elig = (u["n_oligo"] > 1) & u["any_active_unit"].astype(bool) if is_siraj else pd.Series(True, index=u.index)
    for tag, e, se in [("raw", "eps_raw", "se_raw"), ("residual", "eps_residual", "se_residual"), ("latent", "eps_latent", "se_latent"),
                         ("residual_prof", "eps_residual_prof", "se_residual_prof")]:
        z = u[e] / u[se]
        u[f"p_{tag}"] = 2 * norm.sf(np.abs(z))
        u[f"q_{tag}"] = bh(u[f"p_{tag}"].to_numpy())
        thr = 0.25 if tag != "latent" else 0.0       # latent scale has no reporter-unit effect-size threshold
        u[f"pos_{tag}"] = (u[f"q_{tag}"] < 0.05) & (u[e].abs() > thr) & elig
    u.to_csv(OUT / f"labels_{table}_{scope}_{link}.tsv.gz", sep="\t", index=False)
    rows = []
    ref_unit = u["siraj_unit_nonadditive"].astype(bool) if is_siraj else u["is_nonadditive"].astype(bool)

    def jacc(a, b):
        return float((a & b).sum() / max(1, (a | b).sum()))

    for tag in ["raw", "residual", "residual_prof", "latent"]:
        pos = u[f"pos_{tag}"]
        r = {"table": table, "scope": scope, "link": link, "labels": tag, "n_units": len(u), "n_pos_units": int(pos.sum()),
             "frac_pos_units": float(pos.mean()), "n_official_units": int(ref_unit.sum()),
             "official_retained": int((pos & ref_unit).sum()), "official_lost": int((~pos & ref_unit).sum()),
             "new_vs_official": int((pos & ~ref_unit).sum()), "jaccard_vs_official": jacc(pos, ref_unit)}
        if tag != "raw":
            pr = u["pos_raw"]
            r |= {"raw_matched_pos": int(pr.sum()), "retained_vs_raw_matched": int((pos & pr).sum()),
                  "lost_vs_raw_matched": int((~pos & pr).sum()), "new_vs_raw_matched": int((pos & ~pr).sum()),
                  "jaccard_vs_raw_matched": jacc(pos, pr)}
            lost = pr & ~pos
            if lost.any():   # effect shrank vs uncertainty grew
                r["lost_due_to_smaller_effect"] = int((lost & (u.loc[lost.index, {"residual": "eps_residual", "residual_prof": "eps_residual_prof"}.get(tag, "eps_latent")].abs() < u["eps_raw"].abs())
                                                       & (u[f"se_{tag}"] <= u["se_raw"] * 1.1)).sum())
                r["lost_due_to_larger_se"] = int((lost & (u[f"se_{tag}"] > u["se_raw"] * 1.1)).sum())
        if "in_common_set" in u:
            cs = u[u["in_common_set"].astype(bool)]
            pair_pos = cs.groupby("coord_pair")[f"pos_{tag}"].max()
            pair_off = cs.groupby("coord_pair")["is_nonadditive"].max().astype(bool)
            r |= {"t3_pairs": len(pair_pos), "t3_pos_pairs": int(pair_pos.sum()), "t3_official_pos_pairs": int(pair_off.sum()),
                  "t3_retained_official": int((pair_pos & pair_off).sum()), "t3_jaccard_vs_official": jacc(pair_pos, pair_off)}
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(OUT / f"summary_{table}_{scope}_{link}.tsv", sep="\t", index=False)
    print(s.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="siraj_anchored")
    ap.add_argument("--scope", default="shared")
    ap.add_argument("--link", default="sigmoid")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    if a.combine:
        combine(a.table, a.scope, a.link)
    else:
        run_fold(a.table, a.scope, a.link, a.fold)


if __name__ == "__main__":
    main()
