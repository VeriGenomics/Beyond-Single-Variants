#!/usr/bin/env python3
"""Steps 1-6 of the global-nonlinearity protocol (epistasis_correction.py, used unchanged) on Siraj and Abell.

Input table per dataset = the paper's canonical rows (stage1 `in_common_set`; Siraj 8,311 pair x cell-type rows = 2,164
coordinate pairs incl. the 143 T2 units; Abell 1,673 pairs, GM12878 only). y = anchored activities (ε = official ε, verified
to 1e-14), se_h = sqrt(diag Σ) from the count-level noise model, is_T2 = paper T2 rows (Abell: all set pairs, as in the
paper), T3_label = official non-additivity call.

Variants
  protocol : the protocol exactly as written (eps_se = sqrt(sum se_h^2), independent Gaussian noise in the nulls).
  exactcov : sensitivity -- the haplotype noise is correlated (shared REF anchor), so eps_se = sqrt(C'ΣC), conditional-
             effect variances include covariances, and null noise is drawn from N(0, Σ_unit). Steps 4/6 code unchanged
             (they only read eps_se).
Additions (not changing any protocol output):
  * Step 2 null band: the additive prediction and eps share y10/y01 noise with opposite signs, so a negative trend appears
    under additivity. Bin means are compared with the protocol's own noise null (Y_add + noise, 200 reps).
  * noise correlation between eps and the Step-4 feature contrasts (the "approximately independent" caveat).
Usage: run_steps.py --dataset {siraj,abell} --variant {protocol,exactcov}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
# Working directory for outputs: $PREDICTION_TABLES/global_nonlinearity/protocol_v2 (code stays in the repo).
WORK = Path(__import__("os").environ.get("PREDICTION_TABLES", str(Path(__import__("os").environ.get("PROJECT_ROOT", ".")) / "prediction_tables"))) / "global_nonlinearity" / "protocol_v2"
(WORK / "results").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
SCRIPTS = HERE.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import epistasis_correction as ec  # noqa: E402
from lib_io import RES  # noqa: E402

OUT = WORK / "results"
C = ec.SIGNS.astype(float)
HAP = ["00", "10", "01", "11"]


def load(dataset):
    t = f"{dataset}_anchored"
    st = pd.read_csv(RES / "stage1" / f"{t}.tsv.gz", sep="\t", low_memory=False)
    cov = np.load(RES / "stage1" / f"noise_{t}.npz")["cov"]
    keep = st["in_common_set"].to_numpy(bool)
    st, cov = st[keep].reset_index(drop=True), cov[keep]
    df = pd.DataFrame({"unit_id": st["unit_id"], "pair_id": st["coord_pair"], "locus_id": st["locus_id"],
                       "cell_type": st["cell_type"], "variant1": st["variant1"], "variant2": st["variant2"]})
    for i, h in enumerate(HAP):
        df[f"y{h}"] = st[f"y{h}"].to_numpy()
        df[f"se{h}"] = np.sqrt(cov[:, i, i])
    df["is_T2"] = st["is_t2"].to_numpy(bool)
    df["T3_label"] = st["is_nonadditive"].astype(int).to_numpy()
    assert np.allclose(df[[f"y{h}" for h in HAP]].to_numpy() @ C, st["epsilon_reconstructed"].to_numpy(), atol=1e-9)
    return df, cov


# ---------- covariance-aware versions (exactcov variant only) ----------
def draw(L, rng):
    return np.einsum("kij,kj->ki", L, rng.standard_normal((L.shape[0], 4)))


def sig_flips_cov(Y, cov, z=1.96):
    out = np.zeros(len(Y), bool)
    for (a0, b0), (a1, b1) in [((1, 0), (3, 2)), ((2, 0), (3, 1))]:
        e0, e1 = Y[:, a0] - Y[:, b0], Y[:, a1] - Y[:, b1]
        v0 = cov[:, a0, a0] + cov[:, b0, b0] - 2 * cov[:, a0, b0]
        v1 = cov[:, a1, a1] + cov[:, b1, b1] - 2 * cov[:, a1, b1]
        z0, z1 = e0 / np.sqrt(v0), e1 / np.sqrt(v1)
        out |= (np.sign(z0) != np.sign(z1)) & (np.abs(z0) > z) & (np.abs(z1) > z)
    return out


def sign_epistasis_cov(Y, cov, rng, n_sim=1000):
    L = np.linalg.cholesky(cov)
    observed = sig_flips_cov(Y, cov).mean()
    Y_add = Y - ((Y @ C)[:, None] / 4) * C
    null = np.array([sig_flips_cov(Y_add + draw(L, rng), cov).mean() for _ in range(n_sim)])
    return {"pct_sig_flip": 100 * observed, "null_pct_mean": 100 * null.mean(), "null_pct_95": 100 * np.quantile(null, 0.95),
            "p_value": (1 + (null >= observed).sum()) / (1 + n_sim)}


def curvature_test_cov(df, cov, rng, n_splits=5, n_null=100):
    res = []
    for ct, sub in df.groupby("cell_type"):
        idx = sub.index.to_numpy()
        Y = sub[["y00", "y10", "y01", "y11"]].to_numpy()
        L = np.linalg.cholesky(cov[idx])
        Y_add = Y - ((Y @ C)[:, None] / 4) * C
        loci = sub.locus_id.to_numpy()
        center = np.median(Y)
        for fam in ("quad", "sym"):
            kmax = (0.49 if fam == "quad" else 0.95) / np.abs(Y - center).max()
            k_hat, red = ec._fit_family(Y - center, loci, fam, kmax, n_splits)
            null_k, null_red = zip(*[ec._fit_family(Y_add + draw(L, rng) - center, loci, fam, kmax, n_splits)
                                     for _ in range(n_null)])
            null_k, null_red = np.array(null_k), np.array(null_red)
            res.append({"cell_type": ct, "family": fam, "kappa": k_hat, "kappa_null_mean": null_k.mean(),
                        "at_grid_bound": bool(np.isclose(abs(k_hat), kmax)), "pct_mse_reduction": red,
                        "null_reduction_95": np.quantile(null_red, 0.95), "p_null": (1 + (null_red >= red).sum()) / (1 + n_null)})
    return pd.DataFrame(res)


# ---------- additions ----------
def diagnostic_with_null(sub, cov_sub, variant, rng, n_bins=10, n_null=200):
    """protocol bins + noise-null band for the bin means (the protocol's own null construction)."""
    obs = ec.diagnostic_bins(sub, n_bins)
    Y = sub[["y00", "y10", "y01", "y11"]].to_numpy()
    SE = sub[["se00", "se10", "se01", "se11"]].to_numpy()
    Y_add = Y - ((Y @ C)[:, None] / 4) * C
    L = np.linalg.cholesky(cov_sub) if variant == "exactcov" else None
    nb = len(obs)
    nulls = np.empty((n_null, nb))
    for r in range(n_null):
        Yn = Y_add + (draw(L, rng) if L is not None else rng.normal(0, SE))
        add = Yn[:, 1] + Yn[:, 2] - Yn[:, 0]
        b = pd.qcut(add, n_bins, labels=False, duplicates="drop")
        nulls[r, :] = pd.Series(Yn @ C).groupby(b).mean().reindex(range(nb)).to_numpy()
    lo, hi = np.nanpercentile(nulls, [2.5, 97.5], axis=0)
    obs = obs.reset_index(drop=True).assign(decile=np.arange(1, nb + 1), null_mean=np.nanmean(nulls, 0), null_lo=lo, null_hi=hi,
                                            null_rank_p=[(1 + (nulls[:, i] >= obs["mean"].iloc[i]).sum()) / (1 + n_null) for i in range(nb)])
    rho_obs = spearmanr(np.arange(nb), obs["mean"]).statistic
    floor = obs["mean"].iloc[0] > hi[0]
    sat = obs["mean"].iloc[-1] < lo[-1]
    call = "saturating + floor" if (floor and sat) else "saturating" if sat else "floor" if floor else "flat (within additive-noise null)"
    raw_call = "negative trend" if rho_obs < -0.5 else "positive trend" if rho_obs > 0.5 else "no clear trend"
    n_out = int(((obs["mean"] < lo) | (obs["mean"] > hi)).sum())
    return obs, {"trend_call_vs_null": call, "raw_trend_without_null": raw_call, "spearman_decile_vs_mean": rho_obs,
                 "n_deciles_outside_null95": n_out}


def feature_noise_corr(cov):
    yb = np.full(4, 0.25)
    MA = 0.5 * np.array([-1, 1, -1, 1.])
    MB = 0.5 * np.array([-1, -1, 1, 1.])
    ve = np.einsum("i,kij,j->k", C, cov, C)
    out = {}
    for nm, v in [("ybar", yb), ("M_A", MA), ("M_B", MB)]:
        c = np.einsum("i,kij,j->k", C, cov, v) / np.sqrt(ve * np.einsum("i,kij,j->k", v, cov, v))
        out[f"noise_corr_eps_{nm}_median"] = float(np.median(c))
        out[f"noise_corr_eps_{nm}_p95abs"] = float(np.percentile(np.abs(c), 95))
    return out


def main(dataset, variant):
    t0 = time.time()
    rng = np.random.default_rng(20261111 + (0 if variant == "protocol" else 1) + (0 if dataset == "siraj" else 10))
    df, cov = load(dataset)
    df = ec.add_eps(df)                                                     # Step 1
    df["eps_se_diag"] = df["eps_se"]
    df["eps_se_exact"] = np.sqrt(np.einsum("i,kij,j->k", C, cov, C))
    if variant == "exactcov":
        df["eps_se"] = df["eps_se_exact"]
    rep = {"dataset": dataset, "variant": variant, "n_rows": len(df), "n_pairs": int(df.pair_id.nunique()),
           "n_T2": int(df.is_T2.sum()), "n_T3_pos_rows": int(df.T3_label.sum()),
           "eps_se_diag_over_exact_median": float(np.median(df.eps_se_diag / df.eps_se_exact))}
    rep |= feature_noise_corr(cov)
    cells = sorted(df.cell_type.unique())
    groups = [("all cell types", df.index.to_numpy())] + [(ct, df.index[df.cell_type == ct].to_numpy()) for ct in cells]

    diag_rows, diag_calls = [], []                                          # Step 2 (+ null band)
    for name, idx in groups:
        obs, call = diagnostic_with_null(df.loc[idx], cov[idx], variant, rng)
        diag_rows.append(obs.assign(cell_type=name))
        diag_calls.append(call | {"cell_type": name})
    pd.concat(diag_rows).to_csv(OUT / f"diagnostic_bins_{dataset}_{variant}.tsv", sep="\t", index=False)
    print(f"[2] done {time.time() - t0:.0f}s", flush=True)

    sign_rows = []                                                          # Step 3
    for name, idx in groups:
        sub = df.loc[idx]
        for subset, m in [("T2", sub.is_T2.to_numpy()), ("all", np.ones(len(sub), bool))]:
            if m.sum() == 0:
                continue
            if variant == "protocol":
                r = ec.sign_epistasis(sub[m])
            else:
                r = sign_epistasis_cov(sub[m][["y00", "y10", "y01", "y11"]].to_numpy(), cov[idx][m], rng)
            sign_rows.append({"cell_type": name, "subset": subset, "n": int(m.sum())} | r)
    sign = pd.DataFrame(sign_rows)
    sign.to_csv(OUT / f"sign_epistasis_{dataset}_{variant}.tsv", sep="\t", index=False)
    print(f"[3] done {time.time() - t0:.0f}s", flush=True)

    df = ec.ridge_correct(df)                                               # Step 4
    def r2_safe(sub):   # protocol r2_report; a cell type without T2 rows reports the 'all' row only
        return ec.r2_report(sub) if sub.is_T2.sum() >= 3 else ec.r2_report(sub.assign(is_T2=True)).iloc[[0]]
    r2 = pd.concat([r2_safe(df[df.cell_type == ct] if ct != "all cell types" else df).assign(cell_type=ct)
                    for ct in ["all cell types"] + cells], ignore_index=True)
    r2.to_csv(OUT / f"r2_{dataset}_{variant}.tsv", sep="\t", index=False)
    print(f"[4] done {time.time() - t0:.0f}s", flush=True)

    curv = ec.curvature_test(df) if variant == "protocol" else curvature_test_cov(df, cov, rng)   # Step 5
    curv.to_csv(OUT / f"curvature_{dataset}_{variant}.tsv", sep="\t", index=False)
    print(f"[5] done {time.time() - t0:.0f}s", flush=True)

    df, counts = ec.recall_T3(df)                                           # Step 6
    counts_ct = df.groupby("cell_type").apply(lambda g: pd.Series({"orig_pos": int(g.T3_label.sum()), "clean_pos": int(g.T3_clean.sum()),
                                                                  "orig_pos_retained": int(((g.T3_label == 1) & (g.T3_clean == 1)).sum())}))
    rep["T3_counts"] = counts
    rep["T3_counts_by_cell"] = counts_ct.to_dict(orient="index")
    # matched comparison: same BH rule applied to raw eps (what the protocol's rule calls before correction)
    from scipy.stats import norm
    raw_call = ec.bh(2 * norm.sf(np.abs(df.eps / df.eps_se)))
    rep["T3_rule_on_raw_eps"] = {"pos": int(raw_call.sum()), "orig_pos_called": int((raw_call & (df.T3_label == 1)).sum()),
                                 "raw_called_retained_after_clean": int((raw_call & (df.T3_clean == 1)).sum())}
    t2 = df[df.is_T2]
    rep["spearman_eps_vs_clean_T2"] = float(spearmanr(t2.eps, t2.eps_clean).statistic)
    rep["sign_agree_eps_vs_clean_T2"] = float((np.sign(t2.eps) == np.sign(t2.eps_clean)).mean())
    rep["diagnostic_calls"] = diag_calls
    rep["seconds"] = time.time() - t0
    df.drop(columns=[c for c in df.columns if c.startswith("se") and c != "se"]).to_csv(
        OUT / f"units_{dataset}_{variant}.tsv.gz", sep="\t", index=False)
    json.dump(rep, open(OUT / f"report_{dataset}_{variant}.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in rep.items() if k != "diagnostic_calls"}, indent=1, default=float))
    print(sign.round(3).to_string(index=False))
    print(r2.round(3).to_string(index=False))
    print(curv.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["siraj", "abell"])
    ap.add_argument("--variant", required=True, choices=["protocol", "exactcov"])
    a = ap.parse_args()
    main(a.dataset, a.variant)
