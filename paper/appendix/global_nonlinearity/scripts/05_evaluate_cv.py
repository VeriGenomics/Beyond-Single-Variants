#!/usr/bin/env python3
"""Stage 2/3: evaluate out-of-fold predictions from 04_fit_cv.py.

Per (table, weighting, scope, link), on held-out units (each unit predicted exactly once):
  MSE/MAE/RMSE/bias of y11 for additive vs global prediction; improvement = 1 - MSE_global / MSE_add (uncentred: MSE_add = mean
  eps_raw^2); R2_CV(eps) = 1 - sum eps_residual^2 / sum (eps_raw - mean eps_raw)^2 (identity: eps_raw - eps_global = eps_residual);
  precision-weighted versions (w = 1/Var(eps) from the noise model); Pearson/Spearman(eps_raw, eps_global); clipping.
95% CIs: paired locus-clustered bootstrap (2,000 resamples of locus_id). Breakdowns by cell type and REF-activity quintile.
Outputs: results/cv_eval/{metrics,by_cell,by_activity,oof_units}.tsv
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from lib_io import RES, SEED

OUT = RES / "cv_eval"
OUT.mkdir(parents=True, exist_ok=True)
C = np.array([1., -1., -1., 1.])
B = 2000


def load():
    parts = [pd.read_csv(f, sep="\t") for f in sorted(glob.glob(str(RES / "cv" / "*" / "*" / "fold*.tsv.gz")))]
    oof = pd.concat(parts, ignore_index=True)
    # Abell unit_id (= Abell element id) is shared by the 2-3 pairs of a multi-allelic element; every output
    # keeps stage-1 row order within a fold, so an occurrence counter gives a unique row key ("uid").
    fit_keys = ["table", "weighting", "scope", "link"]
    oof["uid"] = (oof["unit_id"].astype(str) + "#" + oof["fold"].astype(str) + "#"
                  + oof.groupby(fit_keys + ["unit_id", "fold"]).cumcount().astype(str))
    meta = []
    for t in oof["table"].unique():
        d = pd.read_csv(RES / "stage1" / f"{t}.tsv.gz", sep="\t", low_memory=False)
        cov = np.load(RES / "stage1" / f"noise_{t}.npz")["cov"]
        d["var_eps"] = np.einsum("i,kij,j->k", C, cov, C)
        d["table"] = t
        d["uid"] = (d["unit_id"].astype(str) + "#" + d["outer_fold"].astype(str) + "#"
                    + d.groupby(["unit_id", "outer_fold"]).cumcount().astype(str))
        keep = ["table", "uid", "cell_type", "locus_id", "y00", "y10", "y01", "y11", "var_eps", "is_t2", "in_common_set",
                "epsilon_official", "is_nonadditive", "coord_pair", "variant_distance"]
        meta.append(d[[c for c in keep if c in d.columns]])
    meta = pd.concat(meta, ignore_index=True)
    oof = oof.merge(meta, on=["table", "uid"], how="left", validate="many_to_one")
    assert oof["locus_id"].notna().all()
    dev = (oof["eps_raw"] - (oof["y11"] - oof["y10"] - oof["y01"] + oof["y00"])).abs().max()
    assert dev < 1e-8, f"row alignment check failed ({dev})"
    prof = sorted(glob.glob(str(RES / "cv_profile" / "*.tsv.gz")))
    if prof:
        pr = pd.concat([pd.read_csv(f, sep="\t") for f in prof], ignore_index=True)
        pr["uid"] = (pr["unit_id"].astype(str) + "#" + pr["fold"].astype(str) + "#"
                     + pr.groupby(fit_keys + ["unit_id", "fold"]).cumcount().astype(str))
        oof = oof.merge(pr.drop(columns=["fold", "unit_id"]), on=["uid", "table", "weighting", "scope", "link"], how="left", validate="one_to_one")
        print(f"profile metrics merged for {oof['prof_loss'].notna().mean():.3f} of OOF rows", flush=True)
    return oof


def boot_ratio(g, num, den, rng, n=B):
    """locus bootstrap CI of 1 - sum(num)/sum(den)"""
    loci, inv = np.unique(g["locus_id"].to_numpy(), return_inverse=True)
    a = np.bincount(inv, weights=g[num].to_numpy(), minlength=len(loci))
    b = np.bincount(inv, weights=g[den].to_numpy(), minlength=len(loci))
    out = np.empty(n)
    for k in range(n):
        cnt = np.bincount(rng.integers(0, len(loci), len(loci)), minlength=len(loci))
        out[k] = 1 - (cnt @ a) / (cnt @ b)
    return np.percentile(out, [2.5, 97.5])


def stats(g, w=None):
    er, eg, es = g["eps_raw"].to_numpy(), g["eps_global"].to_numpy(), g["eps_residual"].to_numpy()
    w = np.ones(len(g)) if w is None else w
    w = w / w.sum()
    mse_a, mse_g = float((w * er ** 2).sum()), float((w * es ** 2).sum())
    mu = float((w * er).sum())
    sst = float((w * (er - mu) ** 2).sum())
    return {"mse_add": mse_a, "mse_global": mse_g, "improvement": 1 - mse_g / mse_a, "r2cv_eps": 1 - mse_g / sst,
            "mae_add": float((w * np.abs(er)).sum()), "mae_global": float((w * np.abs(es)).sum()),
            "bias_add": mu, "bias_global": float((w * es).sum())}


def boot(g, wcol, rng, n=B):
    loci, inv = np.unique(g["locus_id"].to_numpy(), return_inverse=True)
    er, es = g["eps_raw"].to_numpy(), g["eps_residual"].to_numpy()
    w = np.ones(len(g)) if wcol is None else g[wcol].to_numpy()
    # per-locus sufficient sums
    S = np.zeros((len(loci), 5))
    for j, v in enumerate([w, w * er ** 2, w * es ** 2, w * er, None]):
        if v is not None:
            S[:, j] = np.bincount(inv, weights=v, minlength=len(loci))
    imp, r2 = np.empty(n), np.empty(n)
    for b in range(n):
        cnt = np.bincount(rng.integers(0, len(loci), len(loci)), minlength=len(loci))
        s = cnt @ S
        ma, mg, mu = s[1] / s[0], s[2] / s[0], s[3] / s[0]
        imp[b] = 1 - mg / ma
        r2[b] = 1 - mg / (ma - mu ** 2)
    return np.percentile(imp, [2.5, 97.5]), np.percentile(r2, [2.5, 97.5])


def main():
    oof = load()
    oof["w_prec"] = 1.0 / oof["var_eps"]
    oof.to_csv(OUT / "oof_units.tsv.gz", sep="\t", index=False)
    rng = np.random.default_rng(SEED)
    keys = ["table", "weighting", "scope", "link"]
    rows, cells, acts = [], [], []
    for k, g in oof.groupby(keys):
        assert g["uid"].is_unique, k
        rec = dict(zip(keys, k), n=len(g), n_loci=g["locus_id"].nunique())
        st = stats(g)
        rec |= st
        ci_i, ci_r = boot(g, None, rng)
        rec |= {"improvement_lo": ci_i[0], "improvement_hi": ci_i[1], "r2cv_lo": ci_r[0], "r2cv_hi": ci_r[1]}
        sw = stats(g, g["w_prec"].to_numpy())
        rec |= {f"{a}_precw": b for a, b in sw.items()}
        ci_i, ci_r = boot(g, "w_prec", rng)
        rec |= {"improvement_precw_lo": ci_i[0], "improvement_precw_hi": ci_i[1], "r2cv_precw_lo": ci_r[0], "r2cv_precw_hi": ci_r[1]}
        rec["pearson_raw_global"] = pearsonr(g["eps_raw"], g["eps_global"])[0] if g["eps_global"].std() > 0 else np.nan
        rec["spearman_raw_global"] = spearmanr(g["eps_raw"], g["eps_global"])[0] if g["eps_global"].std() > 0 else np.nan
        rec["frac_units_clipped"] = float((g["n_clipped"] > 0).mean())
        rec["frac_haplotypes_clipped"] = float(g["n_clipped"].sum() / (4 * len(g)))
        rec["sd_eps_raw"], rec["sd_eps_global"], rec["sd_eps_residual"] = g["eps_raw"].std(), g["eps_global"].std(), g["eps_residual"].std()
        z = g["eps_residual"] / np.sqrt(g["var_eps"])
        rec["frac_abs_residual_gt_2se"] = float((z.abs() > 2).mean())
        rec["frac_abs_raw_gt_2se"] = float((g["eps_raw"] / np.sqrt(g["var_eps"])).abs().gt(2).mean())
        if "prof_loss" in g and g["prof_loss"].notna().all():
            rec["improvement_profile"] = 1 - g["prof_loss"].sum() / g["prof_loss_lin"].sum()
            rec["improvement_profile_lo"], rec["improvement_profile_hi"] = boot_ratio(g, "prof_loss", "prof_loss_lin", rng)
            ep = g["eps_global_prof"]
            rec["r2_profile_decomp"] = 1 - np.sum((g["eps_raw"] - ep) ** 2) / np.sum((g["eps_raw"] - g["eps_raw"].mean()) ** 2)
            rec["pearson_raw_global_prof"] = pearsonr(g["eps_raw"], ep)[0] if ep.std() > 0 else np.nan
            rec["sd_eps_global_prof"] = ep.std()
            rec["mean_heldout_chi2_per_unit_lin"] = g["prof_loss_lin"].mean()
        t2 = g[g["is_t2"].fillna(False).astype(bool)] if "is_t2" in g else g.iloc[:0]
        if len(t2):
            rec["t2_n"] = len(t2)
            rec["t2_improvement"] = stats(t2)["improvement"]
            rec["t2_sign_concordance_raw_vs_residual"] = float((np.sign(t2["eps_raw"]) == np.sign(t2["eps_residual"])).mean())
            rec["t2_spearman_raw_residual"] = spearmanr(t2["eps_raw"], t2["eps_residual"])[0]
            rec["t2_mean_abs_raw"], rec["t2_mean_abs_residual"] = t2["eps_raw"].abs().mean(), t2["eps_residual"].abs().mean()
        rows.append(rec)
        for ct, gc in g.groupby("cell_type"):
            r = dict(zip(keys, k), cell_type=ct, n=len(gc)) | stats(gc)
            ci_i, ci_r = boot(gc, None, rng, 1000)
            r |= {"improvement_lo": ci_i[0], "improvement_hi": ci_i[1], "r2cv_lo": ci_r[0], "r2cv_hi": ci_r[1]}
            if "prof_loss" in gc and gc["prof_loss"].notna().all():
                r["improvement_profile"] = 1 - gc["prof_loss"].sum() / gc["prof_loss_lin"].sum()
                r["improvement_profile_lo"], r["improvement_profile_hi"] = boot_ratio(gc, "prof_loss", "prof_loss_lin", rng, 1000)
            cells.append(r)
        g = g.copy()
        g["ref_q"] = g.groupby("cell_type")["y00"].transform(lambda x: pd.qcut(x, 5, labels=False, duplicates="drop"))
        for q, gq in g.groupby("ref_q"):
            r = dict(zip(keys, k), ref_quintile=int(q), n=len(gq), y00_median=gq["y00"].median()) | stats(gq)
            r["mean_eps_raw"], r["mean_eps_global"], r["mean_eps_residual"] = gq["eps_raw"].mean(), gq["eps_global"].mean(), gq["eps_residual"].mean()
            if "prof_loss" in gq and gq["prof_loss"].notna().all():
                r["improvement_profile"] = 1 - gq["prof_loss"].sum() / gq["prof_loss_lin"].sum()
                r["improvement_profile_lo"], r["improvement_profile_hi"] = boot_ratio(gq, "prof_loss", "prof_loss_lin", rng, 1000)
                r["mean_eps_global_prof"] = gq["eps_global_prof"].mean()
                r["mean_eps_residual_prof"] = gq["eps_residual_prof"].mean()
            acts.append(r)
    pd.DataFrame(rows).to_csv(OUT / "metrics.tsv", sep="\t", index=False)
    pd.DataFrame(cells).to_csv(OUT / "by_cell.tsv", sep="\t", index=False)
    pd.DataFrame(acts).to_csv(OUT / "by_activity.tsv", sep="\t", index=False)
    show = ["table", "weighting", "scope", "link", "n", "improvement", "improvement_lo", "improvement_hi", "r2cv_eps",
            "improvement_precw", "frac_units_clipped", "pearson_raw_global"]
    print(pd.DataFrame(rows)[show].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
