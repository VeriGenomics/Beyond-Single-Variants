#!/usr/bin/env python3
"""Figures 2-7 and Tables B-E from the stage outputs (skips anything not yet produced).

Fig 2 response curves (outer-fold fits; x = latent rescaled so the 1st/99th activity percentiles map to 0/1)
Fig 3 held-out performance (improvement over additive with locus-bootstrap CI; activity quintiles; additive-null simulation;
      independent-half replication)
Fig 4 decomposition of measured epistasis for the primary model
Fig 5 T2 / T3 original vs corrected
Fig 6 anchored vs pure-log2FC sensitivity
Fig 7 simulations
"""
from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd

import lib_ge as ge
from lib_io import FIG, RES, TAB
from lib_plot import CAT, CELL_COLOR, CELLS, INK, INK2, LINK_COLOR, NULL_FILL, REP_COLOR, plt, save

SEL = json.load(open(RES / "selected_model.json")) if (RES / "selected_model.json").exists() else \
    {"siraj_anchored": {"scope": "shared", "link": "sigmoid"}, "siraj_log2fc": {"scope": "shared", "link": "sigmoid"}}
def S(table):
    """model shown in figures: the forced-correction model when the rule selected the linear link"""
    return SEL.get(table + "__forced", SEL.get(table, {"scope": "shared", "link": "sigmoid"}))


TABLE_LABEL = {"siraj_anchored": "Siraj anchored (primary)", "siraj_log2fc": "Siraj pure log2FC", "abell_anchored": "Abell anchored",
               "abell_anchored_sumcoded": "Abell sum-coded anchor"}


def fig2():
    rows = []
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.6))
    for i, table in enumerate(["siraj_anchored", "siraj_log2fc", "abell_anchored", "abell_anchored_sumcoded"]):
        files = sorted(glob.glob(str(RES / "cv" / table / "gls" / "fold*.json")))
        if not files:
            continue
        d = pd.read_csv(RES / "stage1" / f"{table}.tsv.gz", sep="\t", low_memory=False)
        y = d[["y00", "y10", "y01", "y11"]].to_numpy().ravel()
        ylo, yhi = np.quantile(y, [0.01, 0.99])
        u = np.linspace(-0.15, 1.15, 200)
        ax = axs[0, i]
        for f in files:
            dg = json.load(open(f))
            for fit in dg["fits"]:
                if fit["scope"] != "shared":
                    continue
                lk = ge.link_from_params(fit["link"], fit["params"])
                zlo, zhi = lk.ginv_np(np.array([ylo, yhi]), 1e-6)[0] if fit["link"] == "sigmoid" else lk.ginv_np(np.array([ylo, yhi]))[0]
                if fit["link"] == "ispline":
                    lk2 = ge.link_from_params("ispline", fit["params"])
                    lk2.zlo = lk2.zhi = None
                    zlo, zhi = lk2.ginv_np(np.array([ylo, yhi]))[0]
                    gy = lk2.g_np(zlo + u * (zhi - zlo))
                else:
                    gy = lk.g_np(zlo + u * (zhi - zlo))
                ax.plot(u, gy, color=LINK_COLOR[fit["link"]], lw=1.2, alpha=0.8, label=fit["link"] if dg["fold"] == 0 else None)
                rows.append({"table": table, "fold": dg["fold"], "link": fit["link"], **{k: v for k, v in fit["params"].items() if k != "c"}})
        ax.set_title(TABLE_LABEL[table])
        ax.set_xlabel("latent activity (rescaled: 1st→0, 99th pct→1)")
        if i == 0:
            ax.set_ylabel("reporter activity g(z)")
            ax.legend()
        ax2 = axs[1, i]
        ax2.hist(y, bins=80, color=INK2, alpha=0.6)
        ax2.axvline(ylo, color=INK, lw=0.8)
        ax2.axvline(yhi, color=INK, lw=0.8)
        ax2.set_xlabel("observed activity (all haplotypes)")
        if i == 0:
            ax2.set_ylabel("count")
    fig.tight_layout()
    save(fig, FIG / "fig2_response_curves")
    # per-cell curves for Siraj anchored sigmoid
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    for j, link in enumerate(["sigmoid", "ispline"]):
        for f in sorted(glob.glob(str(RES / "cv" / "siraj_anchored" / "gls" / "fold*.json"))):
            dg = json.load(open(f))
            for fit in dg["fits"]:
                if fit["scope"] != "percell" or fit["link"] != link:
                    continue
                lk = ge.link_from_params(link, fit["params"])
                if link == "ispline":
                    lk.zlo = lk.zhi = None
                lo, hi = fit["train_y_range"]
                yy = np.linspace(lo, hi, 200)
                zz = lk.ginv_np(yy, 1e-6)[0] if link == "sigmoid" else lk.ginv_np(yy)[0]
                uu = (zz - zz.min()) / (zz.max() - zz.min())
                ax[j].plot(uu, yy, color=CELL_COLOR[fit["cell"]], lw=1, alpha=0.8, label=fit["cell"] if dg["fold"] == 0 else None)
        ax[j].set_title(f"per-cell-type {link} (5 outer folds each)")
        ax[j].set_xlabel("latent (rescaled to training range)")
        ax[j].set_ylabel("activity")
    ax[0].legend()
    fig.tight_layout()
    save(fig, FIG / "fig2b_percell_curves")
    pd.DataFrame(rows).to_csv(TAB / "fold_link_parameters.tsv", sep="\t", index=False)


CLIP = -60.0   # inversion-based improvements below this are drawn at the axis edge and labelled


def _null(nul, col, link):
    if nul is None:
        return None
    nn = nul[(nul["scenario"] == "null") & (nul["estimator"] == "main") & (nul["link"] == link)][col]
    return (100 * nn.min(), 100 * nn.max()) if len(nn) else None


def fig3():
    m = pd.read_csv(RES / "cv_eval" / "metrics.tsv", sep="\t")
    sims = RES / "sims" / "sim_summary.tsv"
    nul = pd.read_csv(sims, sep="\t", keep_default_na=False, na_values=[""]) if sims.exists() else None
    fig = plt.figure(figsize=(13, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])
    m = m[(m["link"] != "linear")].sort_values(["table", "weighting", "scope", "link"], ascending=[False, True, False, False])
    lab = [f"{TABLE_LABEL[t].split(' (')[0]} | {w} | {s} | {l}" for t, w, s, l in zip(m["table"], m["weighting"], m["scope"], m["link"])]
    yy = np.arange(len(m))
    for j, (col, title) in enumerate([("improvement", "a  inversion predictor g(g⁻¹y10+g⁻¹y01−g⁻¹y00)"),
                                      ("improvement_profile", "b  frozen-g refit of all four haplotypes")]):
        ax = fig.add_subplot(gs[0, 0] if j == 0 else gs[0, 1:3])
        v, lo, hi = 100 * m[col], 100 * m[f"{col}_lo"], 100 * m[f"{col}_hi"]
        for link in ["sigmoid", "ispline"]:
            band = _null(nul, col, link)
            if band:
                ax.axvspan(*band, color=NULL_FILL, lw=0)
        for k in range(len(m)):
            c = LINK_COLOR[m["link"].iloc[k]]
            x, a, b = v.iloc[k], lo.iloc[k], hi.iloc[k]
            if x < CLIP:
                ax.annotate(f"{x:.0f}%", (CLIP, k), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6, color=INK2)
                ax.plot(CLIP, k, "<", ms=4, color=c)
                continue
            ax.plot([max(a, CLIP), b], [k, k], color=INK2, lw=1)
            ax.plot(x, k, "o", ms=4, color=c)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(yy)
        ax.set_yticklabels(lab if j == 0 else [], fontsize=6)
        ax.set_xlabel("held-out improvement over additive (%), locus-bootstrap 95% CI")
        ax.set_title(title, loc="left")
        if j == 0:
            ax.set_xlim(CLIP - 3, None)
        ax.plot([], [], "o", color=LINK_COLOR["sigmoid"], label="sigmoid")
        ax.plot([], [], "o", color=LINK_COLOR["ispline"], label="I-spline")
        ax.fill_between([], [], color=NULL_FILL, label="additive-null simulations (range)")
        ax.legend(loc="upper left" if j == 0 else "upper right", frameon=True, facecolor="#fcfcfb", edgecolor="none")
    ba = pd.read_csv(RES / "cv_eval" / "by_activity.tsv", sep="\t")
    n_ann = 0
    for j, (col, title) in enumerate([("improvement", "c  inversion, by REF-activity quintile"),
                                      ("improvement_profile", "d  frozen-g refit, by REF-activity quintile")]):
        ax = fig.add_subplot(gs[1, j])
        for t, ls in [("siraj_anchored", "-"), ("siraj_log2fc", "--")]:
            for link in ["sigmoid", "ispline"]:
                b = ba[(ba["table"] == t) & (ba["weighting"] == "gls") & (ba["scope"] == "shared") & (ba["link"] == link)].sort_values("ref_quintile")
                if not len(b) or col not in b:
                    continue
                yv = np.maximum(100 * b[col], CLIP)
                ax.plot(b["ref_quintile"] + 1, yv, ls, color=LINK_COLOR[link], marker="o", ms=3, lw=1.5,
                        label=f"{'anchored' if t.endswith('anchored') else 'log2FC'} shared {link}")
                for q, raw in zip(b["ref_quintile"] + 1, 100 * b[col]):
                    if raw < CLIP:
                        tl = "anchored" if t.endswith("anchored") else "log2FC"
                        ax.annotate(f"{tl} {link}: {raw:.0f}% (clipped)", (q, CLIP), xytext=(6, 2 + 9 * n_ann), textcoords="offset points",
                                    fontsize=6, color=INK2)
                        n_ann += 1
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlabel("REF-activity quintile within cell type (1 = lowest)")
        ax.set_ylabel("improvement (%)")
        ax.set_title(title, loc="left")
        if j == 1:
            ax.legend(fontsize=6)
    ax = fig.add_subplot(gs[1, 2])
    rs = RES / "split_half_profile" / "reproducible_share.tsv"
    if rs.exists():
        r = pd.read_csv(rs, sep="\t")
        strata = [("all units", "all units"), ("|z_F| > 1.96 and |eps_F| > 0.25", "significant in fit half")]
        methods = [("profile (frozen-g refit; upper bound)", "refit (upper bound)", "o"), ("inversion (lower-bound type)", "inversion", "s")]
        xt, x = [], 0
        for link in ["sigmoid", "ispline"]:
            for mname, mlab, mk in methods:
                for k, (st, stlab) in enumerate(strata):
                    q = r[(r["method"] == mname) & (r["link"] == link) & (r["stratum"] == st)]
                    if not len(q):
                        continue
                    q = q.iloc[0]
                    xx = x + (k - 0.5) * 0.3
                    ax.plot([xx, xx], [100 * q["share_g_lo"], 100 * q["share_g_hi"]], color=INK2, lw=1)
                    ax.plot(xx, 100 * q["share_g"], mk, ms=5, color=LINK_COLOR[link], mfc=LINK_COLOR[link] if k == 0 else "#fcfcfb")
                xt.append(f"{link}\n{mlab}")
                x += 1
        ax.plot([], [], "o", color=INK2, label="all units")
        ax.plot([], [], "o", color=INK2, mfc="#fcfcfb", label="|z| > 1.96 and |ε| > 0.25 in fit half")
        ax.legend(fontsize=6, loc="lower left")
        ax.set_xticks(range(len(xt)))
        ax.set_xticklabels(xt, fontsize=6.5)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylabel("share of reproducible ε aligned with g (%)\ncov(ε_global,F, ε_O) / cov(ε_F, ε_O)")
        ax.set_title("e  independent replicate halves (10 splits × 2 directions)", loc="left")
    fig.tight_layout()
    save(fig, FIG / "fig3_cv_performance")


def _decomp_cols(kind):
    return ("eps_global", "eps_residual") if kind == "inversion" else ("eps_global_prof", "eps_residual_prof")


def fig4(kind="profile"):
    oof = pd.read_csv(RES / "cv_eval" / "oof_units.tsv.gz", sep="\t", low_memory=False)
    cg, cr = _decomp_cols(kind)
    fig, axs = plt.subplots(2, 4, figsize=(13, 6))
    for r, table in enumerate(["siraj_anchored", "siraj_log2fc"]):
        sel = S(table)
        g = oof[(oof["table"] == table) & (oof["weighting"] == "gls") & (oof["scope"] == sel["scope"]) & (oof["link"] == sel["link"])]
        if not len(g):
            continue
        assert np.allclose(g["eps_raw"], g[cg] + g[cr])
        t2 = g["is_t2"].fillna(False).astype(bool)
        ax = axs[r, 0]
        ax.scatter(g[cg], g["eps_raw"], s=2, color=REP_COLOR["anchored"], alpha=0.2, lw=0, rasterized=True)
        ax.scatter(g.loc[t2, cg], g.loc[t2, "eps_raw"], s=9, color=REP_COLOR["log2fc"], lw=0, label="T2 units")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_xlabel("ε_global (cross-fitted g)")
        ax.set_ylabel("ε_raw")
        ax.set_title(f"{TABLE_LABEL[table]}: {sel['scope']} {sel['link']} ({kind})", loc="left")
        ax.legend()
        ax = axs[r, 1]
        ax.scatter(g["eps_raw"], g[cr], s=2, color=REP_COLOR["anchored"], alpha=0.2, lw=0, rasterized=True)
        ax.scatter(g.loc[t2, "eps_raw"], g.loc[t2, cr], s=9, color=REP_COLOR["log2fc"], lw=0)
        lim = [-3, 3]
        ax.plot(lim, lim, color=INK, lw=0.8)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("ε_raw")
        ax.set_ylabel("ε_residual = ε_raw − ε_global")
        ax = axs[r, 2]
        bins = np.linspace(0, 2.5, 51)
        ax.hist(g["eps_raw"].abs(), bins=bins, histtype="step", color=INK2, lw=1.5, label="|ε_raw|")
        ax.hist(g[cr].abs(), bins=bins, histtype="step", color=REP_COLOR["anchored"], lw=1.5, label="|ε_residual|")
        ax.set_yscale("log")
        ax.set_xlabel("|interaction|")
        ax.set_ylabel("units")
        ax.legend()
        ax = axs[r, 3]
        gg = g.assign(q=g.groupby("cell_type")["y00"].transform(lambda x: pd.qcut(x, 10, labels=False, duplicates="drop")))
        b = gg.groupby("q").agg(x=("y00", "mean"), raw=("eps_raw", "mean"), res=(cr, "mean"), glob=(cg, "mean"))
        ax.plot(b["x"], b["raw"], color=INK2, marker="o", ms=3, lw=1.5, label="mean ε_raw")
        ax.plot(b["x"], b["glob"], color=LINK_COLOR[sel["link"]], marker="o", ms=3, lw=1.5, label="mean ε_global")
        ax.plot(b["x"], b["res"], color=REP_COLOR["anchored"], marker="o", ms=3, lw=1.5, label="mean ε_residual")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xlabel("REF activity (within-cell decile mean)")
        ax.set_ylabel("mean interaction")
        ax.legend(fontsize=6)
    fig.tight_layout()
    save(fig, FIG / ("fig4_decomposition" if kind == "profile" else "fig4b_decomposition_inversion"))


def fig4b():
    fig4("inversion")


def fig5():
    p2 = RES / "benchmark" / "t2_summary.tsv"
    if not p2.exists():
        return
    t = pd.read_csv(p2, sep="\t")
    series = [("rho_raw", "original ε", INK2), ("rho_residual", "residual ε (inversion)", CAT[3]),
              ("rho_residual_prof", "residual ε (frozen-g refit)", REP_COLOR["anchored"])]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    sel = S("siraj_anchored")
    for j, readout in enumerate(["zero_shot", "linear_probe"]):
        ax = axs[j]
        s = t[(t["table"] == "siraj_anchored") & (t["scope"] == sel["scope"]) & (t["link"] == sel["link"]) & (t["readout"] == readout)]
        x = np.arange(len(s))
        for k, (col, lab, c) in enumerate(series):
            ax.errorbar(x - 0.2 + 0.2 * k, s[col], yerr=[s[col] - s[f"{col}_lo"], s[f"{col}_hi"] - s[col]], fmt="o", color=c, ms=4, lw=1,
                        label=lab if j == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels(s["model"], rotation=30)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_ylabel("Spearman ρ (143 T2 units), locus-bootstrap 95% CI")
        ax.set_title(f"T2 {readout.replace('_', '-')}: anchored, {sel['scope']} {sel['link']}", loc="left")
        if j == 0:
            ax.legend(fontsize=6)
    p3 = RES / "benchmark" / "t3_summary.tsv"
    if p3.exists():
        t3 = pd.read_csv(p3, sep="\t")
        ax = axs[2]
        tag = f"siraj_anchored_{sel['scope']}_{sel['link']}"
        sets = [("official", "official labels", INK2), (f"{tag}:matched_raw", "matched rule, raw ε", CAT[5]),
                (f"{tag}:residual", "matched rule, residual (inversion)", CAT[3]),
                (f"{tag}:residual_prof", "matched rule, residual (frozen-g refit)", REP_COLOR["anchored"])]
        for k, (lab, name, col) in enumerate(sets):
            s = t3[(t3["labels"] == lab) & (t3["readout"] == "zero_shot")]
            if not len(s):
                continue
            x = np.arange(len(s))
            ax.errorbar(x - 0.3 + 0.2 * k, s["auroc"], yerr=[s["auroc"] - s["auroc_lo"], s["auroc_hi"] - s["auroc"]], fmt="o", color=col, ms=4, lw=1,
                        label=f"{name} (n+ = {int(s['n_pos'].iloc[0])})")
            ax.set_xticks(x)
            ax.set_xticklabels(s["model"], rotation=30)
        ax.axhline(0.5, color=INK2, lw=0.6)
        ax.set_ylabel("AUROC (2,164 pairs), pair-bootstrap 95% CI")
        ax.set_title("T3 zero-shot AUROC by label set", loc="left")
        ax.legend(fontsize=6)
    fig.tight_layout()
    save(fig, FIG / "fig5_benchmark")


def fig6():
    oof = pd.read_csv(RES / "cv_eval" / "oof_units.tsv.gz", sep="\t", low_memory=False)
    a = oof[(oof["table"] == "siraj_anchored") & (oof["weighting"] == "gls") & (oof["scope"] == S("siraj_anchored")["scope"]) & (oof["link"] == S("siraj_anchored")["link"])]
    f = oof[(oof["table"] == "siraj_log2fc") & (oof["weighting"] == "gls") & (oof["scope"] == S("siraj_log2fc")["scope"]) & (oof["link"] == S("siraj_log2fc")["link"])]
    m = a.merge(f, on="unit_id", suffixes=("_a", "_f"))
    if not len(m):
        return
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, c, lab in zip(axs, ["eps_raw", "eps_global_prof", "eps_residual_prof"], ["ε_raw", "ε_global (refit)", "ε_residual (refit)"]):
        ax.scatter(m[f"{c}_f"], m[f"{c}_a"], s=2, color=REP_COLOR["anchored"], alpha=0.25, lw=0, rasterized=True)
        t2 = m["is_t2_a"].fillna(False).astype(bool)
        ax.scatter(m.loc[t2, f"{c}_f"], m.loc[t2, f"{c}_a"], s=9, color=REP_COLOR["log2fc"], lw=0, label="T2 units")
        lo, hi = np.nanpercentile(np.r_[m[f"{c}_f"], m[f"{c}_a"]], [0.5, 99.5])
        ax.plot([lo, hi], [lo, hi], color=INK, lw=0.8)
        r = np.corrcoef(m[f"{c}_f"], m[f"{c}_a"])[0, 1]
        rt = np.corrcoef(m.loc[t2, f"{c}_f"], m.loc[t2, f"{c}_a"])[0, 1]
        ax.set_title(f"{lab}: r = {r:.3f} (all), {rt:.3f} (T2)", loc="left")
        ax.set_xlabel(f"{lab}, pure log2FC")
        ax.set_ylabel(f"{lab}, anchored")
    axs[0].legend()
    fig.tight_layout()
    save(fig, FIG / "fig6b_estimator_sensitivity_correction")


def fig7():
    p = RES / "sims" / "sim_summary.tsv"
    if not p.exists():
        return
    s = pd.read_csv(p, sep="\t", keep_default_na=False, na_values=[""])
    s = s[s["estimator"] == "main"]
    scen = list(dict.fromkeys(s["scenario"]))
    panels = [("improvement", "a  inversion improvement (%)", 100), ("improvement_profile", "b  frozen-g refit improvement (%)", 100),
              ("var_frac_raw_from_true_global", "c  share of Var(ε_raw) from true g", 1), ("fpr_residual", "d  FPR of residual test (γ = 0)", 1),
              ("power_residual", "e  power of residual test (γ ≠ 0)", 1)]
    fig, axs = plt.subplots(1, len(panels), figsize=(16, 4.6))
    for j, (col, lab, mult) in enumerate(panels):
        ax = axs[j]
        for k, link in enumerate(["linear", "sigmoid", "ispline"]):
            g = s[s["link"] == link].groupby("scenario")[col].agg(["mean", "min", "max"]).reindex(scen)
            yy = np.arange(len(scen)) + (k - 1) * 0.25
            mn, lo, hi = g["mean"] * mult, g["min"] * mult, g["max"] * mult
            if col == "improvement":
                mn, lo, hi = np.maximum(mn, CLIP), np.maximum(lo, CLIP), np.maximum(hi, CLIP)
            ax.errorbar(mn, yy, xerr=[mn - lo, hi - mn], fmt="o", ms=3, color=LINK_COLOR[link], lw=1, label=link if j == 0 else None)
        if col == "fpr_residual":
            ax.axvline(0.05, color=INK2, lw=0.8)
        if col.startswith("improvement"):
            ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(np.arange(len(scen)))
        ax.set_yticklabels(scen if j == 0 else [], fontsize=7)
        ax.set_title(lab, loc="left")
    axs[0].legend(loc="lower left")
    fig.tight_layout()
    save(fig, FIG / "fig7_simulations")


if __name__ == "__main__":
    for fn in [fig2, fig3, fig4, fig4b, fig5, fig6, fig7]:
        try:
            fn()
            print(f"{fn.__name__} ok", flush=True)
        except FileNotFoundError as e:
            print(f"{fn.__name__} skipped: {e}", flush=True)
