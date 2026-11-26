#!/usr/bin/env python3
"""(a) T2 measured cross-cell reference: Siraj only released an official epsilon in the cell type where a pair
passed significance, so the measured epsilon in the other cell types uses the documented activity-derived fallback
(activity_altalt - activity_altref - activity_refalt + activity_refref = I_exp_fallback; r = 0.98 with the official
value on the 178 rows that have both). Exploratory reference only; the cross-cell matrix itself always scores against
the official epsilon in the measured cell type.
(b) Figure: measured-cell x track-cell Spearman heatmaps (acc_his score), T1 emVar and T2, three models, plus the
measured-vs-measured reference.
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
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

R = (_PT / "cross_cell_type_control")
ROOT = R.parent
FIG = Path(str(_PROJECT_ROOT / "paper_outputs"))
CELLS = ["HCT116", "HepG2", "K562", "SK-N-SH"]
CT = {"HEPG2": "HepG2", "SKNSH": "SK-N-SH"}
INK, INK2 = "#1f1f1e", "#5f5e5a"
CMAP = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "pdf.fonttype": 42, "savefig.dpi": 300})


def t2_measured_reference() -> pd.DataFrame:
    pairs = pd.read_csv(FIG / "tables/common_sets/siraj_pairs.tsv", sep="\t")
    pairs["cell_type"] = pairs["cell_type"].replace(CT)
    pairs["pkey"] = ["|".join(sorted(t)) for t in zip(pairs["variant1"], pairs["variant2"])]
    fb = pairs.drop_duplicates(["pkey", "cell_type"]).set_index(["pkey", "cell_type"])["I_exp_fallback"]
    t2 = pairs[pairs["is_nonadditive"] & pairs["I_exp_official"].notna()]
    t2 = t2[t2["cell_type"].isin(CELLS)]
    on = t2[["I_exp_official", "I_exp_fallback"]].dropna()
    print(f"official vs fallback epsilon in the measured cell: Spearman {spearmanr(on.iloc[:, 0], on.iloc[:, 1])[0]:.3f} (n={len(on)})")
    rows = []
    for c in CELLS:
        u = t2[t2["cell_type"] == c]
        for c2 in CELLS:
            if c2 == c:
                continue
            x = pd.DataFrame({"y": u["I_exp_official"].to_numpy(),
                              "other": [fb.get((k, c2), np.nan) for k in u["pkey"]]}).dropna()
            rows.append({"task": "T2 (143 pairs)", "measured_cell": c, "other_cell": c2, "n": len(x),
                         "meas_vs_meas_rho": spearmanr(x["y"], x["other"])[0] if len(x) >= 10 else np.nan,
                         "note": "official epsilon in measured cell vs activity-derived fallback epsilon in other cell"})
    out = pd.DataFrame(rows)
    print(out.pivot(index="measured_cell", columns="other_cell", values="meas_vs_meas_rho").round(2).to_string())
    return out


def heat(ax, M, title, diag=True, fmt="{:.2f}", lim=0.6):
    # fixed symmetric scale centred on 0 (values beyond the limit saturate; all cells are annotated)
    ax.imshow(np.clip(M, -lim, lim), cmap=CMAP, norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                ax.text(j, i, "—", ha="center", va="center", color=INK2, fontsize=8)
                continue
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", color=INK, fontsize=8,
                    fontweight="bold" if (diag and i == j) else "normal")
        if diag:
            ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.4))
    ax.set_xticks(range(4), CELLS, rotation=35, ha="right", fontsize=7.5)
    ax.set_yticks(range(4), CELLS, fontsize=7.5)
    ax.set_title(title, fontsize=9, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    t2ref = t2_measured_reference()
    t2ref.to_csv(R / "results/C2_t2_measured_reference.tsv", sep="\t", index=False)
    m = pd.read_csv(R / "results/C1_cross_cell_matrix.tsv", sep="\t")
    s = pd.read_csv(R / "results/C1_specificity_summary.tsv", sep="\t")
    ref = pd.read_csv(R / "results/C1_reference_similarity.tsv", sep="\t")
    m, s = m[m["score"] == "acc_his"], s[s["score"] == "acc_his"]
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.6))
    for r, task in enumerate(["T1 emVar", "T2 (143 pairs)"]):
        for c, model in enumerate(["Enformer", "Borzoi", "AlphaGenome"]):
            x = m[(m["task"] == task) & (m["model"] == model)]
            M = x.pivot(index="measured_cell", columns="track_cell", values="rho").loc[CELLS, CELLS].to_numpy()
            ss = s[(s["task"] == task) & (s["model"] == model) & (s["summary"] == "mean row contrast, paired (primary)")].iloc[0]
            heat(axes[r, c], M, f"{model}, {task.split(' (')[0]}\nΔ matched − mismatched {ss['difference']:+.2f} "
                                f"[{ss['ci_lo']:+.2f}, {ss['ci_hi']:+.2f}]")
            if c == 0:
                axes[r, c].set_ylabel("MPRA measured in", fontsize=8.5)
            if r == 1:
                axes[r, c].set_xlabel("model tracks from", fontsize=8.5)
        # reference: measured effect in one cell type vs measured effect in another
        if task == "T1 emVar":
            rr = ref[(ref["task"] == task) & (ref["model"] == "Enformer") & (ref["score"] == "acc_his")]
            R_ = rr.pivot(index="measured_cell", columns="other_cell", values="meas_vs_meas_rho").loc[CELLS, CELLS].to_numpy()
        else:
            R_ = t2ref.pivot(index="measured_cell", columns="other_cell", values="meas_vs_meas_rho").reindex(index=CELLS, columns=CELLS).to_numpy()
        np.fill_diagonal(R_, np.nan)
        heat(axes[r, 3], R_, f"Reference: measured vs measured\n({'emVar effects' if r == 0 else 'ε; other cell = activity-derived'})", diag=False, lim=1.0)
        if r == 1:
            axes[r, 3].set_xlabel("measured in (other cell type)", fontsize=8.5)
    fig.suptitle("Cross-cell-type prediction on Siraj MPRA (zero-shot, accessibility + histone score; Spearman ρ; "
                 "boxed = paper's cell-type mapping; Δ = paired, 95% CI)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
    for ext in ("pdf", "png"):
        fig.savefig(R / f"figures/cross_cell_type_heatmaps.{ext}")
    print("figure written")


if __name__ == "__main__":
    main()
