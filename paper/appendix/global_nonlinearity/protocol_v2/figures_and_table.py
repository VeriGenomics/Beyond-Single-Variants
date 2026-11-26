#!/usr/bin/env python3
"""Figure for Step 2 (decile means of eps vs additive prediction, with the protocol's additive-noise null band) and the
protocol's results table (per dataset x cell type) for both variants -> figures/, results/results_table_{variant}.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# Working directory for outputs: $PREDICTION_TABLES/global_nonlinearity/protocol_v2 (code stays in the repo).
WORK = Path(__import__("os").environ.get("PREDICTION_TABLES", str(Path(__import__("os").environ.get("PROJECT_ROOT", ".")) / "prediction_tables"))) / "global_nonlinearity" / "protocol_v2"
(WORK / "results").mkdir(parents=True, exist_ok=True)
SCRIPTS = HERE.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
from lib_plot import CELL_COLOR, INK2, NULL_FILL, plt, save  # noqa: E402

RES, FIG = WORK / "results", WORK / "figures"
FIG.mkdir(exist_ok=True)
PANELS = [("siraj", "all cell types"), ("siraj", "K562"), ("siraj", "HepG2"), ("siraj", "HCT116"), ("siraj", "SK-N-SH"),
          ("siraj", "A549"), ("abell", "GM12878")]


def figure(variant):
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 4.6), sharex=True)
    axes = axes.ravel()
    for ax, (ds, ct) in zip(axes, PANELS):
        d = pd.read_csv(RES / f"diagnostic_bins_{ds}_{variant}.tsv", sep="\t")
        d = d[d["cell_type"] == ct]
        col = CELL_COLOR.get(ct, INK2)
        ax.fill_between(d["decile"], d["null_lo"], d["null_hi"], color=NULL_FILL, lw=0, label="additive + noise null (95%)")
        ax.plot(d["decile"], d["null_mean"], color=INK2, lw=1, ls="--")
        ax.errorbar(d["decile"], d["mean"], yerr=d["sem"], color=col, marker="o", ms=4, lw=1.5, capsize=0, label="observed mean ± SEM")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(f"{'Siraj' if ds == 'siraj' else 'Abell'} · {ct}")
    axes[-1].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, l, loc="center")
    for ax in axes[[0, 4]]:
        ax.set_ylabel("mean ε")
    fig.supxlabel("decile of additive prediction y10 + y01 − y00", fontsize=8)
    fig.tight_layout()
    save(fig, FIG / f"step2_diagnostic_{variant}")


def fmt_ci(v, lo, hi, d=3):
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def table(variant):
    lines = []
    for ds in ["siraj", "abell"]:
        rep = json.load(open(RES / f"report_{ds}_{variant}.json"))
        sign = pd.read_csv(RES / f"sign_epistasis_{ds}_{variant}.tsv", sep="\t")
        r2 = pd.read_csv(RES / f"r2_{ds}_{variant}.tsv", sep="\t")
        cv = pd.read_csv(RES / f"curvature_{ds}_{variant}.tsv", sep="\t")
        calls = {c["cell_type"]: c for c in rep["diagnostic_calls"]}
        cells = ["all cell types"] + sorted(k for k in calls if k != "all cell types") if ds == "siraj" else ["all cell types"]
        lines += [f"\n### {ds.capitalize()} ({variant})\n", "| quantity | " + " | ".join(cells) + " |", "|---" * (len(cells) + 1) + "|"]

        def row(name, f):
            lines.append(f"| {name} | " + " | ".join(f(c) for c in cells) + " |")

        row("Diagnostic trend (Step 2; vs additive-noise null)", lambda c: f"{calls[c]['trend_call_vs_null']} ({calls[c]['n_deciles_outside_null95']}/10 deciles outside)")

        def flips(c, s):
            x = sign[(sign.cell_type == c) & (sign.subset == s)]
            if not len(x):
                return "—"
            x = x.iloc[0]
            return f"{x.pct_sig_flip:.1f}% ({x.null_pct_95:.1f}%; p={x.p_value:.3f}; n={int(x.n)})"
        row("Significant sign flips, T2 (null 95%)", lambda c: flips(c, "T2"))
        row("Significant sign flips, all pairs (null 95%)", lambda c: flips(c, "all"))

        def r2s(c):
            x = r2[r2.cell_type == c].set_index("subset")
            a = x.loc["all"]
            t = f"{x.loc['T2', 'r2_oof']:.3f}" if "T2" in x.index else "—"
            return f"{a.r2_oof:.3f} / {t} / {100 * a.r2_of_reliable_var:.0f}% (rel. {a.reliability:.2f})"
        row("R² of ε (all / T2 / % of reliable var, all)", r2s)

        def curv(c, fam):
            x = cv[(cv.family == fam) & ((cv.cell_type == c) if c != "all cell types" else cv.cell_type.isin(cells))]
            if c == "all cell types":
                return "per cell type →" if ds == "siraj" else curv("GM12878", fam)
            x = x.iloc[0]
            b = " AT GRID BOUND" if x.at_grid_bound else ""
            return f"{x.pct_mse_reduction:.2f}% ({x.null_reduction_95:.2f}%, p={x.p_null:.2f}){b}"
        row("Curvature quad: MSE reduction (null 95%, p)", lambda c: curv(c, "quad"))
        row("Curvature sym: MSE reduction (null 95%, p)", lambda c: curv(c, "sym"))
        tc = rep["T3_counts"]
        byc = rep["T3_counts_by_cell"]
        row("T3 positives (rows): original → cleaned (retained)",
            lambda c: f"{tc['orig_pos']} → {tc['clean_pos']} ({tc['orig_pos_retained']})" if c == "all cell types"
            else f"{byc[c]['orig_pos']} → {byc[c]['clean_pos']} ({byc[c]['orig_pos_retained']})")
        lines.append(f"\nSpearman(ε, ε_clean) on T2 = {rep['spearman_eps_vs_clean_T2']:.3f}; sign agreement {100 * rep['sign_agree_eps_vs_clean_T2']:.1f}%. "
                     f"Same BH rule on raw ε: {rep['T3_rule_on_raw_eps']['pos']} positives ({rep['T3_rule_on_raw_eps']['orig_pos_called']} of the official ones), "
                     f"{rep['T3_rule_on_raw_eps']['raw_called_retained_after_clean']} retained after cleaning. eps_se diag/exact = {rep['eps_se_diag_over_exact_median']:.2f}. "
                     f"Noise corr(ε, ȳ / M_A / M_B) median {rep['noise_corr_eps_ybar_median']:.2f} / {rep['noise_corr_eps_M_A_median']:.2f} / {rep['noise_corr_eps_M_B_median']:.2f}.")
    for f, title in [(f"t2_rescore_{variant}.tsv", "T2 ρ per model: original → cleaned [paired Δ CI]"), (f"t3_rescore_{variant}.tsv", "T3 AUROC per model")]:
        if not (RES / f).exists():
            continue
        t = pd.read_csv(RES / f, sep="\t")
        lines += [f"\n### {title} ({variant})\n"]
        if f.startswith("t2"):
            lines += ["| dataset | readout | model | n | ρ original | ρ cleaned | Δ [95% CI] |", "|---|---|---|---|---|---|---|"]
            for r in t.itertuples():
                lines.append(f"| {r.dataset} | {r.readout} | {r.model} | {r.n} | {fmt_ci(r.rho_orig, r.rho_orig_lo, r.rho_orig_hi)} | "
                             f"{fmt_ci(r.rho_clean, r.rho_clean_lo, r.rho_clean_hi)} | {fmt_ci(r.diff, r.diff_lo, r.diff_hi)} |")
        else:
            p = t.pivot_table(index=["dataset", "readout", "model"], columns="labels", values="auroc")
            n = t.groupby("labels")[["n_pos"]].first()
            cols = ["official", "protocol BH rule on raw eps", "protocol BH rule on eps_clean (T3_clean)"]
            lines += ["| dataset | readout | model | " + " | ".join(cols) + " |", "|---" * 6 + "|"]
            for idx, r in p.iterrows():
                lines.append("| " + " | ".join(idx) + " | " + " | ".join(f"{r[c]:.3f}" for c in cols) + " |")
            npos = t.groupby(["dataset", "readout", "labels"])["n_pos"].first().unstack()
            lines.append("\nPositive pairs: " + "; ".join(f"{d}/{ro}: " + ", ".join(f"{c} {int(npos.loc[(d, ro), c])}" for c in cols)
                                                           for d, ro in npos.index))
    (RES / f"results_table_{variant}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    for v in ["protocol", "exactcov"]:
        figure(v)
        table(v)
