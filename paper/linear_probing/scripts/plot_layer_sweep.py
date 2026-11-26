#!/usr/bin/env python3
"""Appendix B figure: per-layer out-of-fold T1 and T2 Spearman for NT and Evo2.

Every value is read from the probe outputs on disk -- nothing is typed in by hand. Layers are
placed on a RELATIVE-DEPTH axis (layer index / last block index) so two architectures of different
depth (NT 28 blocks, Evo2 31) are comparable on one x-axis; the post-final-norm readout has no
depth coordinate, so it is drawn as an open marker in its own slot past x=1 rather than being
pretended onto the line.
"""
from __future__ import annotations
import json, glob
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(".")
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

# (layer name -> relative depth). None = the post-final-norm readout, drawn separately.
DEPTH = {
    "nt":   {"layer_1": 1/28, "layer_7": 7/28, "layer_15": 15/28, "layer_22": 22/28,
             "layer_28": 28/28, "emb_layer_norm_after": None},
    "evo2": {"blocks.4": 4/31, "blocks.10": 10/31, "blocks.16": 16/31, "blocks.24": 24/31,
             "blocks.31": 31/31, "norm": None},
}
STYLE = {"nt":   dict(color="#1f77b4", marker="o", label="Nucleotide Transformer"),
         "evo2": dict(color="#ff7f0e", marker="s", label="Evo 2")}
SHORT = {"nt": lambda l: l.replace("layer_", ""), "evo2": lambda l: l.replace("blocks.", "")}
DATASETS = ["siraj", "abell", "kircher"]
TITLES = {"siraj": "Siraj", "abell": "Abell", "kircher": "Kircher"}
NORM_X = 1.22  # slot for the post-final-norm marker


def t1(model, ds, layer):
    p = ROOT / f"single_variant_results/secondary_layer_sweep/{model}/{ds}/{layer}/probe_summary.tsv"
    if not p.exists():
        return None
    s = pd.read_csv(p, sep="\t")
    m = s[s.scope == "macro_average_unweighted"] if "scope" in s.columns else s
    return float((m if len(m) else s).spearman.iloc[-1])


def t2(model, ds, layer):
    p = ROOT / f"pair_transfer_results/pair_metrics_{model}_{ds}.tsv"
    if not p.exists():
        return None
    d = pd.read_csv(p, sep="\t")
    r = d[(d.metric_block == "T2_continuous") & (d.layer == layer)]
    return float(r.spearman.iloc[0]) if len(r) else None


def collect():
    rows = []
    for task, fn in (("T1", t1), ("T2", t2)):
        for ds in DATASETS:
            for model, depths in DEPTH.items():
                for layer, d in depths.items():
                    v = fn(model, ds, layer)
                    if v is not None:
                        rows.append({"task": task, "dataset": ds, "model": model, "layer": layer,
                                     "relative_depth": d, "is_final_norm": d is None, "spearman": v})
    return pd.DataFrame(rows)


def main():
    df = collect()
    df.to_csv(OUT / "layer_sweep_figure_data.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.9), sharex=True)
    for r, task in enumerate(("T1", "T2")):
        for c, ds in enumerate(DATASETS):
            ax = axes[r, c]
            sub = df[(df.task == task) & (df.dataset == ds)]
            if sub.empty:
                ax.text(0.5, 0.5, "n/a — no diplotypes" if (task == "T2" and ds == "kircher")
                        else "not run", ha="center", va="center", style="italic",
                        color="#888", transform=ax.transAxes, fontsize=10)
            for model, st in STYLE.items():
                m = sub[sub.model == model]
                line = m[~m.is_final_norm].sort_values("relative_depth")
                if len(line):
                    ax.plot(line.relative_depth, line.spearman, ls="--", lw=2,
                            ms=7, mec="white", mew=0.8, zorder=3,
                            **{k: v for k, v in st.items() if k != "label"})
                    # direct-label the best prespecified layer only -- never every point
                    b = line.loc[line.spearman.idxmax()]
                    # NT label below, Evo2 above: with both best layers often at similar depth
                    # and value, a shared offset overlaps them into an unreadable smear
                    dy, va = ((10, "bottom") if model == "evo2" else (-13, "top"))
                    # a best layer at either extreme puts its label off the axis; anchor it inward
                    if b.relative_depth < 0.15:   ha, dx = "left", 2
                    elif b.relative_depth > 0.85: ha, dx = "right", -2
                    else:                         ha, dx = "center", 0
                    ax.annotate(f"{SHORT[model](b.layer)}: {b.spearman:.3f}",
                                (b.relative_depth, b.spearman), textcoords="offset points",
                                xytext=(dx, dy), ha=ha, va=va, fontsize=8.5, color="#333")
                fin = m[m.is_final_norm]
                if len(fin):  # open marker: no depth coordinate, so not on the line
                    ax.plot([NORM_X], [float(fin.spearman.iloc[0])], marker=st["marker"],
                            mfc="none", mec=st["color"], mew=2, ms=9, ls="none", zorder=3)
            ax.axhline(0, color="#b0b0b0", lw=1, zorder=1)
            ax.axvline(1.11, color="#d8d8d8", lw=1, ls=":", zorder=1)
            ax.set_xticks([0, .25, .5, .75, 1, NORM_X])
            ax.set_xticklabels(["0", ".25", ".5", ".75", "1", "final\nnorm"])
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(labelsize=9)
            if r == 0:
                ax.set_title(TITLES[ds], fontsize=13, pad=10)
            if c == 0:
                ax.set_ylabel(f"{task}  out-of-fold Spearman " + r"$\rho$", fontsize=11)
            if r == 1:
                ax.set_xlabel("relative depth (layer / last layer)", fontsize=10)
        # One y-scale per row, computed from the DATA. Taking it from get_ylim() lets an EMPTY
        # panel (Kircher T2) contribute matplotlib's default 0-1 and flatten the whole row.
        vals = df[df.task == task].spearman
        lo, hi = float(vals.min()), float(vals.max())
        pad = 0.18 * (hi - lo)          # headroom for the direct labels
        for a in axes[r]:
            a.set_ylim(lo - pad, hi + pad)

    h = [plt.Line2D([], [], color=s["color"], marker=s["marker"], ls="--", lw=2, ms=7,
                    label=s["label"]) for s in STYLE.values()]
    h.append(plt.Line2D([], [], color="#444", marker="o", mfc="none", mew=2, ls="none", ms=9,
                        label="post-final-norm output"))
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=11,
               bbox_to_anchor=(0.5, 1.005))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_layer_sweep.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {OUT}/fig_layer_sweep.png / .pdf and layer_sweep_figure_data.csv")
    print(f"  {len(df)} points: " + ", ".join(
        f"{t}/{m}={len(df[(df.task==t)&(df.model==m)])}" for t in ("T1","T2") for m in ("nt","evo2")))


if __name__ == "__main__":
    main()
