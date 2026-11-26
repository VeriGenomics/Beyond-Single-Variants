#!/usr/bin/env python3
"""Figure: AlphaGenome zero-shot epistasis metrics vs input context length.

Reads results/context_sweep_metrics.tsv (+ bootstrap CIs) written by evaluate_context_sweep.py.
Colors follow the paper's figure palette (paper/analysis/scripts/common.py).
"""

from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SWEEP = (_PT / "context_length_sweep")
RES = SWEEP / "results"
WIDTH_ORDER = ["16kb", "100kb", "300kb", "500kb", "1mb"]
WIDTH_BP = {"16kb": 2**14, "100kb": 2**17, "300kb": 2**18, "500kb": 2**19, "1mb": 2**20}
NATIVE_CONTEXT = {"enformer": 196_608, "borzoi": 524_288}
COLORS = {"alphagenome": "#B279A2", "enformer": "#4C78A8", "borzoi": "#72B7B2", "distance": "#888888"}
INK, MUTED = "#222222", "#6b6b6b"

PANELS = [
    ("siraj", "T2", "spearman_rho", "official non-additive pairs, sign-harmonised ref/alt epsilon (siraj_epsilon_sign_fix)",
     "Siraj T2: interaction Spearman ρ (sign-harmonised ε)"),
    ("siraj", "T3", "auroc", None, "Siraj T3: non-additive AUROC"),
    ("siraj", "T3", "ap", None, "Siraj T3: non-additive AP"),
    ("abell", "T2", "spearman_rho", "19 official non-additive pairs (Fig. 3)", "Abell T2: Spearman ρ (19 pairs)"),
    ("abell", "T3", "auroc", None, "Abell T3: non-additive AUROC"),
    ("siraj", "T1_pair_variants(supplementary)", "spearman_rho", "significant (emVar) subset",
     "Supp.: single-variant ρ, Siraj pair emVars"),
]


def label_kb(bp: int) -> str:
    return f"{bp // 1024} kb" if bp < 2**20 else "1 Mb"


def main() -> None:
    m = pd.read_csv(RES / "context_sweep_metrics.tsv", sep="\t")
    boot_path = RES / "context_sweep_delta_vs_16kb_bootstrap.tsv"
    boot = pd.read_csv(boot_path, sep="\t") if boot_path.exists() else pd.DataFrame()

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8))
    for ax, (ds, task, metric, pop, title) in zip(axes.flat, PANELS):
        sel = (m["dataset"] == ds) & (m["task"] == task) & (m["metric"] == metric)
        if pop is not None:
            sel &= m["population"] == pop
        d = m[sel]
        if d.empty:
            ax.set_visible(False)
            continue
        ag = d[(d["model"] == "alphagenome") & d["config"].isin(WIDTH_ORDER)].copy()
        ag["bp"] = ag["config"].map(WIDTH_BP)
        ag = ag.sort_values("bp")
        n = int(ag["n"].iloc[0]) if len(ag) else int(d["n"].iloc[0])

        # Bootstrap 95% CI on AlphaGenome's metric (T2 rho over the Fig. 3 rows; T3 AUROC).
        btask = {("T2", "spearman_rho"): "T2 spearman_rho", ("T3", "auroc"): "T3 auroc"}.get((task, metric))
        if ds == "siraj" and task == "T2":
            btask = "T2 spearman_rho (sign-harmonised)"  # Siraj epsilon: ref/alt convention
        if btask and not boot.empty and (ds != "abell" or task != "T2"):
            b = boot[(boot["dataset"] == ds) & (boot["task"] == btask)].copy()
            b["bp"] = b["width"].map(WIDTH_BP)
            b = b.sort_values("bp")
            ax.fill_between(b["bp"], b["value_ci_low"], b["value_ci_high"], color=COLORS["alphagenome"],
                            alpha=0.15, linewidth=0)
        ax.plot(ag["bp"], ag["value"], "-o", color=COLORS["alphagenome"], lw=2, ms=7,
                markeredgecolor="white", markeredgewidth=1.5, label="AlphaGenome (this sweep)", zorder=3)

        paper = d[(d["model"] == "alphagenome") & (d["config"] == "paper_16kb")]
        if len(paper):
            ax.plot([WIDTH_BP["16kb"]], paper["value"], "D", ms=8, mfc="none", mec=INK, mew=1.3,
                    label="AlphaGenome, paper (16 kb)", zorder=4)
        for model, bp in NATIVE_CONTEXT.items():
            ref = d[(d["model"] == model) & (d["config"] == "paper_16kb")]
            if len(ref):
                ax.plot([bp], ref["value"], "s", ms=7, color=COLORS[model], markeredgecolor="white",
                        markeredgewidth=1.2, label=f"{model.capitalize()} (paper, native context)", zorder=3)
        dist = d[(d["model"] == "distance") & (d["config"] == "paper_16kb")]
        if len(dist):
            ax.axhline(float(dist["value"].iloc[0]), color=COLORS["distance"], ls="--", lw=1.5,
                       label="1/distance baseline", zorder=1)
        if metric == "auroc":
            ax.axhline(0.5, color=MUTED, lw=0.8, ls=":", zorder=0)
        elif metric == "spearman_rho":
            ax.axhline(0.0, color=MUTED, lw=0.8, ls=":", zorder=0)

        ax.set_xscale("log", base=2)
        ax.set_xticks(list(WIDTH_BP.values()))
        ax.set_xticklabels([label_kb(v) for v in WIDTH_BP.values()], color=INK)
        ax.minorticks_off()
        ax.set_title(f"{title}\n(n = {n:,})", fontsize=10, color=INK)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["left", "bottom"]:
            ax.spines[s].set_color("#bbbbbb")
        ax.tick_params(colors=MUTED, labelsize=9)
    for ax in axes[1]:
        ax.set_xlabel("AlphaGenome input context (bp, log scale)", color=INK, fontsize=9)

    handles, labels = {}, {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ["pdf", "png"]:
        fig.savefig(RES / f"alphagenome_context_sweep.{ext}", dpi=200)
    print(f"wrote {RES / 'alphagenome_context_sweep.pdf'}")


if __name__ == "__main__":
    main()
