#!/usr/bin/env python3
"""Stage 1 diagnostics (before fitting): is there a trend of eps with activity, beyond what shared noise produces?

For each representation (anchored = primary, log2fc = sensitivity) and cell type:
  y_add = y10 + y01 - y00, eps_raw = y11 - y_add.
  Plot A: eps_raw vs y_add (20 quantile bins, mean +/- locus-bootstrap 95% CI) with an ADDITIVE-NULL band: data simulated with
          zero interaction (true y_h = per-unit additive GLS fit) plus noise ~ N(0, Sigma_i) from the noise model (200 draws).
          Shared noise (y10, y01 enter eps with -1 and y_add with +1) produces a negative slope under this null.
  Plot A': noise-independent version from count-level replicate halves: eps from half B vs y_add from half A (and vice versa),
          averaged over 50 splits -> no shared measurement noise between axes.
  Plot B: y11 vs y_add with identity line.
  Extras: eps and |eps| vs REF activity, activity distributions, anchored vs log2fc activities.
Statistics: Spearman(eps_raw, y_add) observed vs additive-null distribution, and split-half Spearman; slope of top-vs-bottom
activity decile means. Outputs: figures/fig1_*, results/diagnostics/*.tsv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import lib_ge as ge
from lib_io import FIG, RES, SEED
from lib_plot import CELL_COLOR, CELLS, INK, INK2, NULL_FILL, REP_COLOR, plt, save

OUT = RES / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
C = np.array([1., -1., -1., 1.])
NB = 20
NSIM = 200


def binned(x, y, loci, edges, rng, nboot=500):
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    mx = np.array([x[b == i].mean() if (b == i).any() else np.nan for i in range(len(edges) - 1)])
    my = np.array([y[b == i].mean() if (b == i).any() else np.nan for i in range(len(edges) - 1)])
    lu, inv = np.unique(loci, return_inverse=True)
    sums = np.zeros((len(lu), len(edges) - 1))
    cnts = np.zeros_like(sums)
    np.add.at(sums, (inv, b), y)
    np.add.at(cnts, (inv, b), 1)
    bs = np.empty((nboot, len(edges) - 1))
    for k in range(nboot):
        w = np.bincount(rng.integers(0, len(lu), len(lu)), minlength=len(lu))
        with np.errstate(invalid="ignore"):
            bs[k] = (w @ sums) / (w @ cnts)
    return mx, my, np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)


def additive_truth(Y, cov):
    fit = ge.fit_link("linear", Y, ge.whitening(cov, len(Y)))
    return fit["latent"] @ ge.MIX.numpy().T


def main():
    rng = np.random.default_rng(SEED)
    rh = np.load(RES / "stage1" / "replicate_halves.npz")
    stats_rows, curves = [], []
    for rep in ["anchored", "log2fc"]:
        d = pd.read_csv(RES / "stage1" / f"siraj_{rep}.tsv.gz", sep="\t", low_memory=False)
        cov = np.load(RES / "stage1" / f"noise_siraj_{rep}.npz")["cov"]
        Y = d[["y00", "y10", "y01", "y11"]].to_numpy()
        T = additive_truth(Y, cov)
        Lc = np.linalg.cholesky(cov + 1e-10 * np.eye(4))
        d["y_add"] = Y[:, 1] + Y[:, 2] - Y[:, 0]
        d["eps"] = Y @ C
        pos = pd.Series(np.arange(len(rh["keys"])), index=rh["keys"]).loc[d["unit_id"]].to_numpy()
        A, Bh = rh["A"][:, :, pos], rh["B"][:, :, pos]                # (S,4,n) count-level halves
        addA = A[:, 1] + A[:, 2] - A[:, 0]
        addB = Bh[:, 1] + Bh[:, 2] - Bh[:, 0]
        epsA, epsB = np.einsum("i,sin->sn", C, A), np.einsum("i,sin->sn", C, Bh)
        for ct in CELLS:
            m = (d["cell_type"] == ct).to_numpy()
            x, y, loci = d.loc[m, "y_add"].to_numpy(), d.loc[m, "eps"].to_numpy(), d.loc[m, "locus_id"].to_numpy()
            edges = np.quantile(x, np.linspace(0, 1, NB + 1))
            mx, my, lo, hi = binned(x, y, loci, edges, rng)
            # additive null
            null_rho, null_bins = [], []
            for s in range(NSIM):
                Ys = T[m] + np.einsum("nij,nj->ni", Lc[m], rng.standard_normal((m.sum(), 4)))
                xs, ys = Ys[:, 1] + Ys[:, 2] - Ys[:, 0], Ys @ C
                null_rho.append(spearmanr(xs, ys)[0])
                bs = np.clip(np.searchsorted(edges, xs, side="right") - 1, 0, NB - 1)
                null_bins.append([ys[bs == i].mean() if (bs == i).any() else np.nan for i in range(NB)])
            null_bins = np.array(null_bins)
            rho = spearmanr(x, y)[0]
            # split-half, both directions, averaged over splits
            sh_rho = []
            for s in range(A.shape[0]):
                for xa, ya in [(addA[s, m], epsB[s, m]), (addB[s, m], epsA[s, m])]:
                    ok = np.isfinite(xa) & np.isfinite(ya)
                    sh_rho.append(spearmanr(xa[ok], ya[ok])[0])
            sh_x = np.concatenate([addA[:, m].ravel(), addB[:, m].ravel()])
            sh_y = np.concatenate([epsB[:, m].ravel(), epsA[:, m].ravel()])
            ok = np.isfinite(sh_x) & np.isfinite(sh_y)
            sh_edges = np.quantile(sh_x[ok], np.linspace(0, 1, NB + 1))
            sb = np.clip(np.searchsorted(sh_edges, sh_x[ok], side="right") - 1, 0, NB - 1)
            sh_mx = np.array([sh_x[ok][sb == i].mean() for i in range(NB)])
            sh_my = np.array([sh_y[ok][sb == i].mean() for i in range(NB)])
            dec = np.quantile(x, [0.1, 0.9])
            stats_rows.append({"representation": rep, "cell_type": ct, "n": int(m.sum()), "spearman_eps_vs_yadd": rho,
                               "null_mean": float(np.mean(null_rho)), "null_lo": float(np.percentile(null_rho, 2.5)),
                               "null_hi": float(np.percentile(null_rho, 97.5)),
                               "excess_over_null": rho - float(np.mean(null_rho)),
                               "p_null_one_sided_lower": float((np.array(null_rho) <= rho).mean()),
                               "split_half_spearman_mean": float(np.mean(sh_rho)),
                               "split_half_spearman_lo": float(np.percentile(sh_rho, 2.5)), "split_half_spearman_hi": float(np.percentile(sh_rho, 97.5)),
                               "mean_eps_top_decile_yadd": float(y[x >= dec[1]].mean()), "mean_eps_bottom_decile_yadd": float(y[x <= dec[0]].mean()),
                               "spearman_abs_eps_vs_y00": spearmanr(d.loc[m, "y00"], np.abs(y))[0],
                               "spearman_eps_vs_y00": spearmanr(d.loc[m, "y00"], y)[0]})
            for i in range(NB):
                curves.append({"representation": rep, "cell_type": ct, "bin": i, "x": mx[i], "mean_eps": my[i], "lo": lo[i], "hi": hi[i],
                               "null_lo": np.nanpercentile(null_bins[:, i], 2.5), "null_hi": np.nanpercentile(null_bins[:, i], 97.5),
                               "null_mean": np.nanmean(null_bins[:, i]), "splithalf_x": sh_mx[i], "splithalf_mean_eps": sh_my[i]})
            print(f"{rep} {ct}: rho={rho:.3f} null={np.mean(null_rho):.3f} [{np.percentile(null_rho, 2.5):.3f},{np.percentile(null_rho, 97.5):.3f}] "
                  f"split-half={np.mean(sh_rho):.3f}", flush=True)
        d.to_csv(OUT / f"units_{rep}.tsv.gz", sep="\t", index=False, columns=["unit_id", "cell_type", "locus_id", "y00", "y_add", "eps", "y11"])
    st = pd.DataFrame(stats_rows)
    cv = pd.DataFrame(curves)
    st.to_csv(OUT / "diagnostic_stats.tsv", sep="\t", index=False)
    cv.to_csv(OUT / "diagnostic_curves.tsv", sep="\t", index=False)
    plot(cv, st)


def plot(cv, st):
    for rep in ["anchored", "log2fc"]:
        u = pd.read_csv(OUT / f"units_{rep}.tsv.gz", sep="\t")
        fig, axs = plt.subplots(4, 5, figsize=(11, 8.4))
        for j, ct in enumerate(CELLS):
            c = cv[(cv["representation"] == rep) & (cv["cell_type"] == ct)]
            s = st[(st["representation"] == rep) & (st["cell_type"] == ct)].iloc[0]
            uu = u[u["cell_type"] == ct]
            col = CELL_COLOR[ct]
            ax = axs[0, j]
            ax.fill_between(c["x"], c["null_lo"], c["null_hi"], color=NULL_FILL, lw=0, label="additive null (95%)")
            ax.fill_between(c["x"], c["lo"], c["hi"], color=col, alpha=0.25, lw=0)
            ax.plot(c["x"], c["mean_eps"], color=col, marker="o", ms=3, label="observed bin mean")
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_title(f"{ct} (n={len(uu)})\nρ={s.spearman_eps_vs_yadd:.2f}, null {s.null_mean:.2f}")
            if j == 0:
                ax.set_ylabel("ε_raw (bin mean)")
                ax.legend(loc="upper right")
            ax.set_xlabel("additive prediction y_add")
            ax = axs[1, j]
            ax.plot(c["splithalf_x"], c["splithalf_mean_eps"], color=col, marker="o", ms=3)
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_title(f"independent halves ρ={s.split_half_spearman_mean:.2f}")
            if j == 0:
                ax.set_ylabel("ε (half B) vs y_add (half A)")
            ax.set_xlabel("y_add (count-level, other half)")
            ax = axs[2, j]
            ax.scatter(uu["y_add"], uu["y11"], s=2, color=col, alpha=0.25, lw=0, rasterized=True)
            lim = [min(uu["y_add"].min(), uu["y11"].min()), max(uu["y_add"].max(), uu["y11"].max())]
            ax.plot(lim, lim, color=INK, lw=0.8)
            ax.plot(c["x"], c["x"] + c["mean_eps"], color=INK2, lw=1.5)
            if j == 0:
                ax.set_ylabel("observed y11")
            ax.set_xlabel("y_add = y10 + y01 − y00")
            ax = axs[3, j]
            q = pd.qcut(uu["y00"], 10, labels=False, duplicates="drop")
            g = uu.assign(q=q, aeps=uu["eps"].abs()).groupby("q").agg(x=("y00", "mean"), e=("eps", "mean"), a=("aeps", "mean"))
            ax.plot(g["x"], g["e"], color=col, marker="o", ms=3, label="mean ε")
            ax.plot(g["x"], g["a"], color=INK2, marker="s", ms=3, lw=1.2, label="mean |ε|")
            ax.axhline(0, color=INK2, lw=0.8)
            if j == 0:
                ax.set_ylabel("ε by REF-activity decile")
                ax.legend(loc="upper right")
            ax.set_xlabel("REF activity y00")
        fig.suptitle(f"Global-nonlinearity diagnostics, Siraj, {rep} activities", y=1.0)
        fig.tight_layout()
        save(fig, FIG / f"fig1_diagnostics_{rep}")
    # activity distributions and estimator agreement
    an = pd.read_csv(RES / "stage1" / "siraj_anchored.tsv.gz", sep="\t", low_memory=False)
    fc = pd.read_csv(RES / "stage1" / "siraj_log2fc.tsv.gz", sep="\t", low_memory=False)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3))
    for ct in CELLS:
        m = an["cell_type"] == ct
        axs[0].hist(an.loc[m, "y00"], bins=60, histtype="step", color=CELL_COLOR[ct], lw=1.5, label=ct, density=True)
    axs[0].set_xlabel("REF activity (log2 RNA/plasmid)")
    axs[0].set_ylabel("density")
    axs[0].legend()
    axs[1].scatter(fc["y11"], an["y11"], s=2, color=REP_COLOR["anchored"], alpha=0.3, lw=0, rasterized=True)
    lim = [an["y11"].min(), an["y11"].max()]
    axs[1].plot(lim, lim, color=INK, lw=0.8)
    axs[1].set_xlabel("y11, pure log2FC")
    axs[1].set_ylabel("y11, anchored (REF log2FC + skew)")
    axs[2].scatter(fc["epsilon_reconstructed"], an["epsilon_reconstructed"], s=2, color=REP_COLOR["anchored"], alpha=0.3, lw=0, rasterized=True)
    t2 = an["is_t2"].astype(bool)
    axs[2].scatter(fc.loc[t2, "epsilon_reconstructed"], an.loc[t2, "epsilon_reconstructed"], s=10, color=REP_COLOR["log2fc"], lw=0, label="T2 (143)")
    lim = [-3, 3]
    axs[2].plot(lim, lim, color=INK, lw=0.8)
    axs[2].set_xlabel("ε from pure log2FC")
    axs[2].set_ylabel("ε anchored (= official on T2)")
    axs[2].legend()
    fig.tight_layout()
    save(fig, FIG / "fig6a_estimator_agreement")


if __name__ == "__main__":
    main()
