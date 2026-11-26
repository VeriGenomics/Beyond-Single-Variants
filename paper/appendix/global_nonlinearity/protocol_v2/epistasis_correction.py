"""Global-nonlinearity controls for MPRA epistasis (Appendix E.7).

Expects a DataFrame `df` with one row per (pair, cell_type):
  pair_id, locus_id, cell_type, y00, y10, y01, y11, se00, se10, se01, se11,
  is_T2 (bool), T3_label (0/1, original), and one column per model setting
  with the model's predicted interaction, e.g. I_Enformer_zs, I_Borzoi_probe ...
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, norm
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

RNG = np.random.default_rng(0)
SIGNS = np.array([1, -1, -1, 1])  # eps contrast over (y00, y10, y01, y11)


# ---------- Step 1: epistasis and its SE ----------
def add_eps(df):
    df = df.copy()
    df["eps"] = df.y11 - df.y10 - df.y01 + df.y00
    df["eps_se"] = np.sqrt(df.se00**2 + df.se10**2 + df.se01**2 + df.se11**2)
    return df


# ---------- Step 2: model-free diagnostic (binned trend) ----------
def diagnostic_bins(df, n_bins=10):
    add_pred = df.y10 + df.y01 - df.y00
    bins = pd.qcut(add_pred, n_bins, duplicates="drop")
    return df.groupby(bins, observed=True)["eps"].agg(["mean", "sem", "count"])


# ---------- Step 3: significant sign epistasis + noise null ----------
def sig_flips(Y, SE, z=1.96):
    y00, y10, y01, y11 = Y.T
    s00, s10, s01, s11 = SE.T
    out = np.zeros(len(Y), bool)
    for e0, v0, e1, v1 in [
        (y10 - y00, s10**2 + s00**2, y11 - y01, s11**2 + s01**2),  # A on bg 0 / bg B
        (y01 - y00, s01**2 + s00**2, y11 - y10, s11**2 + s10**2),  # B on bg 0 / bg A
    ]:
        z0, z1 = e0 / np.sqrt(v0), e1 / np.sqrt(v1)
        out |= (np.sign(z0) != np.sign(z1)) & (np.abs(z0) > z) & (np.abs(z1) > z)
    return out


def sign_epistasis(df, n_sim=1000):
    Y = df[["y00", "y10", "y01", "y11"]].to_numpy()
    SE = df[["se00", "se10", "se01", "se11"]].to_numpy()
    observed = sig_flips(Y, SE).mean()
    # null: project onto the additive subspace (remove eps), re-add noise
    Y_add = Y - (df.eps.to_numpy()[:, None] / 4) * SIGNS
    null = np.array([sig_flips(Y_add + RNG.normal(0, SE), SE).mean() for _ in range(n_sim)])
    return {"pct_sig_flip": 100 * observed,
            "null_pct_mean": 100 * null.mean(),
            "null_pct_95": 100 * np.quantile(null, 0.95),
            "p_value": (1 + (null >= observed).sum()) / (1 + n_sim)}


# ---------- Step 4: regress eps on activity + main effects (per cell type) ----------
def features(df):
    y_bar = 0.25 * (df.y00 + df.y10 + df.y01 + df.y11)
    M_A = 0.5 * (df.y11 + df.y10 - df.y01 - df.y00)
    M_B = 0.5 * (df.y11 - df.y10 + df.y01 - df.y00)
    return np.column_stack([y_bar, M_A + M_B, M_A * M_B, M_A**2 + M_B**2])


def ridge_correct(df, n_splits=5):
    df = df.copy()
    df["eps_global"] = np.nan
    for ct, sub in df.groupby("cell_type"):
        X, y = features(sub), sub.eps.to_numpy()
        pred = np.zeros(len(sub))
        k = min(n_splits, sub.locus_id.nunique())
        for tr, te in GroupKFold(n_splits=k).split(X, y, groups=sub.locus_id):
            pipe = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(),
                                 RidgeCV(alphas=np.logspace(-2, 5, 30)))
            pipe.fit(X[tr], y[tr])
            pred[te] = pipe.predict(X[te])
        df.loc[sub.index, "eps_global"] = pred
    df["eps_clean"] = df.eps - df.eps_global
    return df


def r2_report(df):
    rows = []
    for name, sub in [("all", df), ("T2", df[df.is_T2])]:
        r2 = r2_score(sub.eps, sub.eps_global)                       # NOT clipped
        rel = 1 - np.mean(sub.eps_se**2) / np.var(sub.eps)            # reliable fraction of var(eps)
        rows.append({"subset": name, "n": len(sub), "r2_oof": r2, "reliability": rel,
                     "r2_of_reliable_var": r2 / rel if rel > 0 else np.nan})
    return pd.DataFrame(rows)


# ---------- Step 5: one-parameter curvature tests ----------
# T maps the observed scale to a latent scale where effects should be additive.
# k = 0 is the identity (no global nonlinearity) in both families.
#   "quad": T(y) = y + k*y^2           one-sided curvature (floor OR ceiling)
#   "sym" : k>0 -> T = arctanh(k*y)/k  readout saturates at both ends
#           k<0 -> T = arcsinh(|k|y)/|k|  readout expands at both ends
def _T(y, k, fam):
    if abs(k) < 1e-10:
        return y
    if fam == "quad":
        return y + k * y**2
    if k > 0:
        return np.arctanh(np.clip(k * y, -0.999999, 0.999999)) / k
    return np.arcsinh(-k * y) / -k


def _Tinv(z, k, fam):
    if abs(k) < 1e-10:
        return z
    if fam == "quad":
        return (-1 + np.sqrt(np.clip(1 + 4 * k * z, 1e-12, None))) / (2 * k)
    if k > 0:
        return np.tanh(k * z) / k
    return np.sinh(-k * z) / -k


def _pred_y11(Yc, k, fam):
    t = _T(Yc[:, 1], k, fam) + _T(Yc[:, 2], k, fam) - _T(Yc[:, 0], k, fam)
    return _Tinv(t, k, fam)


def _fit_family(Yc, loci, fam, kmax, n_splits):
    grid = np.linspace(-kmax, kmax, 201)

    def best_k(rows):
        return grid[np.argmin([np.mean((_pred_y11(Yc[rows], k, fam) - Yc[rows, 3])**2) for k in grid])]

    err_k, err_0 = [], []
    for tr, te in GroupKFold(n_splits=min(n_splits, len(np.unique(loci)))).split(Yc, groups=loci):
        kh = best_k(tr)
        err_k.append(np.mean((_pred_y11(Yc[te], kh, fam) - Yc[te, 3])**2))
        err_0.append(np.mean((_pred_y11(Yc[te], 0.0, fam) - Yc[te, 3])**2))
    return best_k(np.arange(len(Yc))), 100 * (1 - np.mean(err_k) / np.mean(err_0))


def curvature_test(df, n_splits=5, n_null=100):
    """Fit k per cell type & family; calibrate against a noise-matched additive null.

    Noisy inputs bias k (esp. the 'sym' family) even when the readout is linear, so
    the evidence for global nonlinearity is observed vs. null, NOT k's raw CI.
    """
    res = []
    for ct, sub in df.groupby("cell_type"):
        Y = sub[["y00", "y10", "y01", "y11"]].to_numpy()
        SE = sub[["se00", "se10", "se01", "se11"]].to_numpy()
        eps = (Y * SIGNS).sum(1)
        Y_add = Y - (eps[:, None] / 4) * SIGNS          # same pairs, interaction removed
        loci = sub.locus_id.to_numpy()
        center = np.median(Y)
        for fam in ("quad", "sym"):
            kmax = (0.49 if fam == "quad" else 0.95) / np.abs(Y - center).max()
            k_hat, red = _fit_family(Y - center, loci, fam, kmax, n_splits)
            null_k, null_red = zip(*[_fit_family(Y_add + RNG.normal(0, SE) - center, loci, fam, kmax, n_splits)
                                     for _ in range(n_null)])
            null_k, null_red = np.array(null_k), np.array(null_red)
            res.append({"cell_type": ct, "family": fam, "kappa": k_hat,
                        "kappa_null_mean": null_k.mean(),
                        "at_grid_bound": bool(np.isclose(abs(k_hat), kmax)),
                        "pct_mse_reduction": red,
                        "null_reduction_95": np.quantile(null_red, 0.95),
                        "p_null": (1 + (null_red >= red).sum()) / (1 + n_null)})
    return pd.DataFrame(res)


# ---------- Step 6: re-call T3 labels on eps_clean ----------
def bh(p, alpha=0.05):
    p = np.asarray(p)
    order = np.argsort(p)
    thresh = alpha * np.arange(1, len(p) + 1) / len(p)
    passed = p[order] <= thresh
    out = np.zeros(len(p), bool)
    if passed.any():
        out[order[: np.flatnonzero(passed).max() + 1]] = True
    return out


def recall_T3(df, alpha=0.05):
    df = df.copy()
    p = 2 * norm.sf(np.abs(df.eps_clean / df.eps_se))
    df["T3_clean"] = bh(p, alpha).astype(int)
    kept = ((df.T3_label == 1) & (df.T3_clean == 1)).sum()
    return df, {"orig_pos": int(df.T3_label.sum()), "clean_pos": int(df.T3_clean.sum()),
                "orig_pos_retained": int(kept)}


# ---------- Step 7: rescore models ----------
def boot_spearman(a, b, n_boot=1000):
    a, b = np.asarray(a), np.asarray(b)
    rho = spearmanr(a, b).statistic
    bs = []
    for _ in range(n_boot):
        i = RNG.integers(0, len(a), len(a))
        bs.append(spearmanr(a[i], b[i]).statistic)
    return rho, np.nanquantile(bs, 0.025), np.nanquantile(bs, 0.975)


def rescore(df, model_cols):
    t2 = df[df.is_T2]
    rows = []
    for m in model_cols:
        r0 = boot_spearman(t2[m], t2.eps)
        r1 = boot_spearman(t2[m], t2.eps_clean)
        rows.append({"model": m, "T2_rho_orig": r0[0], "T2_rho_clean": r1[0],
                     "T2_clean_CI": f"[{r1[1]:.2f}, {r1[2]:.2f}]",
                     "T3_AUROC_orig": roc_auc_score(df.T3_label, df[m].abs()),
                     "T3_AUROC_clean": roc_auc_score(df.T3_clean, df[m].abs()),
                     "T3_AUPRC_clean": average_precision_score(df.T3_clean, df[m].abs())})
    out = pd.DataFrame(rows)
    out.attrs["rho_eps_vs_clean_T2"] = spearmanr(t2.eps, t2.eps_clean).statistic
    return out


def run_all(df, model_cols):
    df = add_eps(df)
    report = {"diagnostic": diagnostic_bins(df), "sign_epistasis_T2": sign_epistasis(df[df.is_T2]),
              "sign_epistasis_all": sign_epistasis(df)}
    df = ridge_correct(df)
    report["r2"] = r2_report(df)
    report["curvature"] = curvature_test(df)
    df, report["T3_counts"] = recall_T3(df)
    report["rescore"] = rescore(df, model_cols)
    return df, report
