#!/usr/bin/env python3
"""T1-T2 gap per readout family (joint locus-group bootstrap), figures and the complete results table."""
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
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import B2_evaluate as B2

R = (_PT / "track_family_sensitivity")
res, F = R / "results", R / "figures"
MODELS = B2.MODELS
FAMS = ["acc", "his", "tx", "acc_his", "acc_tx", "all4", "cage", "rna"]
SHORT = {"acc": "Access.", "his": "Histone", "tx": "Transcr.", "acc_his": "Acc+His\n(orig.)", "acc_tx": "Acc+Tx", "all4": "All 4",
         "cage": "CAGE", "rna": "RNA", "orig_t3": "Orig. T3"}
FCOL = {"acc": "#2a78d6", "his": "#1baf7a", "tx": "#eb6834", "acc_his": "#52514e", "acc_tx": "#6250d6", "all4": "#9a9a9a",
        "cage": "#e87ba4", "rna": "#eda100", "orig_t3": "#0b0b0b"}
MLAB = {"enformer": "Enformer", "borzoi": "Borzoi", "alphagenome": "AlphaGenome"}
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececea",
                     "axes.axisbelow": True, "legend.frameon": False})


def gap_bootstrap(n_boot=2000):
    rng = np.random.default_rng(B2.SEED + 1)
    pf = B2.add_families(pd.read_csv(res / "B1_pair_families_siraj.tsv.gz", sep="\t"))
    sf = B2.add_families(pd.read_csv(res / "B1_single_families_siraj.tsv.gz", sep="\t"))
    folds = pd.read_csv(_PAPER / "linear_probing/splits/siraj_probe_folds.tsv", sep="\t")
    lg = dict(zip(folds["variant_id"], folds["locus_group"]))
    pairs = pd.read_csv(B2.FIG / "tables/common_sets/siraj_pairs.tsv", sep="\t")
    svs = pd.read_csv(B2.FIG / "tables/common_sets/siraj_single_variant.tsv", sep="\t")
    gt = pd.read_csv(B2.ROOT / "pair_haplotype/zero_shot/siraj/ground_truth/siraj_pair_level_table.hg38.tsv", sep="\t", low_memory=False)
    gt["cell_type"] = gt["cell_type"].replace(B2.CT)
    t2u = pairs[pairs["is_nonadditive"] & pairs["I_exp_official"].notna()].merge(
        gt[gt["mpra_epsilon"].notna()][["variant1", "variant2", "cell_type", "mpra_epsilon"]], on=["variant1", "variant2", "cell_type"])
    t2u["locus_group"] = t2u["variant1"].map(lg)
    rows = []
    for model in MODELS:
        u2 = t2u.merge(pf[pf["model"] == model], on=["pair_id", "cell_type"], how="left")
        sm = sf[sf["model"] == model]
        # matched variants, each tagged with its pair's locus group
        mv = pd.concat([u2[["variant1", "cell_type", "locus_group"]].rename(columns={"variant1": "variant_key"}),
                        u2[["variant2", "cell_type", "locus_group"]].rename(columns={"variant2": "variant_key"})]).drop_duplicates(["variant_key", "cell_type"])
        um = mv.merge(svs[["variant_key", "cell_type", "experimental_effect"]], on=["variant_key", "cell_type"]).merge(sm, on=["variant_key", "cell_type"], how="left")
        for f in FAMS:
            a, b = u2.dropna(subset=[f]), um.dropna(subset=[f])
            if len(a) < 10 or len(b) < 10:
                rows.append({"model": model, "family": f, "T1_matched": np.nan, "T2": np.nan, "gap": np.nan, "note": "unavailable"})
                continue
            grp = sorted(set(a["locus_group"]) | set(b["locus_group"]))
            gi = {g: i for i, g in enumerate(grp)}
            ca, cb = a["locus_group"].map(gi).to_numpy(), b["locus_group"].map(gi).to_numpy()
            t1v, t2v = spearmanr(b[f], b["experimental_effect"])[0], spearmanr(a[f], a["mpra_epsilon"])[0]
            g = []
            for _ in range(n_boot):
                w = np.bincount(rng.integers(0, len(grp), len(grp)), minlength=len(grp))
                ia, ib = np.repeat(np.arange(len(a)), w[ca]), np.repeat(np.arange(len(b)), w[cb])
                g.append(spearmanr(b[f].to_numpy()[ib], b["experimental_effect"].to_numpy()[ib])[0] - spearmanr(a[f].to_numpy()[ia], a["mpra_epsilon"].to_numpy()[ia])[0])
            rows.append({"model": model, "family": f, "family_label": B2.LABEL[f], "n_T1_matched": len(b), "n_T2": len(a), "T1_matched": t1v, "T2": t2v,
                         "gap": t1v - t2v, "gap_ci_lo": np.nanpercentile(g, 2.5), "gap_ci_hi": np.nanpercentile(g, 97.5),
                         "frac_boot_gap_gt0": float(np.mean(np.array(g) > 0))})
    out = pd.DataFrame(rows)
    out.to_csv(res / "B3_T1_T2_gap_by_family.tsv", sep="\t", index=False)
    print(out.round(3).to_string(index=False))
    return out


def fig_main(m):
    tasks = [("T1 significant", "siraj", "spearman", "T1: significant single variants (Siraj emVars)"),
             ("T1 matched (T2 constituent variants)", "siraj", "spearman", "T1: constituent variants of the T2 pairs"),
             ("T2 (corrected eps, 143 pairs)", "siraj", "spearman", "T2: interaction, corrected ε (143 pairs)"),
             ("T3 (candidate pool)", "siraj", "auroc", "T3: non-additive pair detection, AUROC")]
    fig, axes = plt.subplots(len(tasks), 3, figsize=(15, 13), sharey="row")
    for r_, (task, ds, met, title) in enumerate(tasks):
        fams = FAMS + (["orig_t3"] if task.startswith("T3") else [])
        for c_, model in enumerate(MODELS):
            a = axes[r_, c_]
            d = m[(m.task == task) & (m.dataset == ds) & (m.model == model) & (m.metric == met)]
            for i, f in enumerate(fams):
                rr = d[d.family == f]
                if rr.empty or not np.isfinite(rr["value"].iloc[0]):
                    a.text(i, 0.01 if met != "auroc" else 0.51, "n/a", ha="center", va="bottom", fontsize=7.5, color="#888")
                    continue
                rr = rr.iloc[0]
                sec = str(rr.get("unit_set", "")).startswith("own")
                a.bar(i, rr.value - (0.5 if met == "auroc" else 0), 0.75, bottom=0.5 if met == "auroc" else 0, color=FCOL[f],
                      alpha=0.55 if sec else 1, edgecolor="white", zorder=3, hatch="..." if sec else None)
                a.errorbar(i, rr.value, yerr=[[rr.value - rr.ci_lo], [rr.ci_hi - rr.value]], fmt="none", ecolor="#0b0b0b", capsize=2, zorder=4)
            a.axhline(0.5 if met == "auroc" else 0, color="#52514e", lw=0.8)
            a.set_xticks(range(len(fams)), [SHORT[f] for f in fams], fontsize=7.5)
            if r_ == 0:
                a.set_title(MLAB[model], fontsize=11, pad=20)
            if c_ == 0:
                a.set_ylabel(title.split(":")[0] + (" AUROC" if met == "auroc" else " Spearman ρ"))
                a.text(0, 1.02, title, transform=a.transAxes, fontsize=9.5, color="#333")
    fig.text(0.01, -0.005, "Bars: zero-shot score from each prespecified track family on identical units within a model (dotted, faded = CAGE-/RNA-only on their own "
             "available units); 95% CIs from 2,000 locus-group bootstraps. n/a = no tracks of that modality for these units.", fontsize=8.5, color="#52514e")
    fig.tight_layout()
    F.mkdir(exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(F / f"track_family_sensitivity_siraj.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_gap(g):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = 0
    ticks = []
    for model in MODELS:
        for f in ["acc", "his", "tx", "acc_his", "acc_tx", "all4", "cage", "rna"]:
            rr = g[(g.model == model) & (g.family == f)]
            if rr.empty or not np.isfinite(rr["gap"].iloc[0]):
                ax.text(x, 0.02, "n/a", ha="center", fontsize=7, color="#888")
            else:
                rr = rr.iloc[0]
                ax.errorbar(x, rr.gap, yerr=[[rr.gap - rr.gap_ci_lo], [rr.gap_ci_hi - rr.gap]], fmt="o", color=FCOL[f], ms=6, capsize=2, mec="white")
            ticks.append((x, SHORT[f].replace("\n", " ")))
            x += 1
        ax.text(x - 4.5, 0.82, MLAB[model], ha="center", fontsize=10)
        x += 1
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.set_xticks([t for t, _ in ticks], [l for _, l in ticks], rotation=55, ha="right", fontsize=7.5)
    ax.set_ylabel("T1 matched ρ − T2 ρ (Spearman)")
    ax.set_ylim(-0.5, 0.9)
    ax.set_title("Does the single-variant vs interaction gap persist across readout families? (Siraj, matched pairs, joint bootstrap)", loc="left", fontsize=10)
    for ext in ["png", "pdf"]:
        fig.savefig(F / f"T1_T2_gap_by_family.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    m = pd.read_csv(res / "B2_track_family_metrics.tsv", sep="\t")
    g = gap_bootstrap()
    fig_main(m)
    fig_gap(g)
    # complete results table (wide-friendly long CSV)
    keep = m[m["metric"] != "n_available_units"].copy()
    avail = m[m["metric"] == "n_available_units"][["task", "dataset", "model", "family", "value", "n_units"]].rename(
        columns={"value": "n_units_with_family", "n_units": "n_units_in_set"})
    full = keep.merge(avail, on=["task", "dataset", "model", "family"], how="left")
    full.to_csv(R / "track_family_sensitivity_results.csv", index=False)
    pd.read_csv(res / "B2_paired_differences.tsv", sep="\t").to_csv(R / "track_family_paired_differences.csv", index=False)
    print("wrote tables and figures")


if __name__ == "__main__":
    main()
