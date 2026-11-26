#!/usr/bin/env python3
"""Paired-bootstrap CIs (same scheme as evaluate_context_sweep.py: 1,000 resamples of units) for the two rows the
main evaluation reports without a delta: Siraj T3 AP, and the supplementary single-variant rho on the pair variants
(all and emVar subset). Each width vs the 16 kb sweep point. Point values are asserted against context_sweep_metrics.tsv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_context_sweep as E  # noqa: E402

N_BOOT, SEED = 1000, 13
WIDTHS = ["16kb", "100kb", "300kb", "500kb", "1mb"]


def sv_units(dataset: str, width: str) -> pd.DataFrame:
    """Same computation as E.t1_on_pair_variants, returning per-unit predictions."""
    src = E.ag_dir(dataset, width)
    cols = ["chrom", "pos1", "ref1", "alt1", "pos2", "ref2", "alt2", "cell_type", "output_type", "target_description", "pred_delta1", "pred_delta2"]
    df = pd.read_csv(src / "raw_all_scored_tracks_pair_long.tsv.gz", sep="\t", usecols=cols, low_memory=False)
    df["modality"] = E.primary.classify_modality(df)
    df = df[df["modality"].isin(["accessibility", "histone"])]
    parts = []
    for k in ["1", "2"]:
        p = df[["chrom", f"pos{k}", f"ref{k}", f"alt{k}", "cell_type", "modality", f"pred_delta{k}"]].copy()
        p["variant_key"] = p["chrom"].astype(str) + ":" + p[f"pos{k}"].astype(str) + ":" + p[f"ref{k}"].astype(str) + ":" + p[f"alt{k}"].astype(str)
        parts.append(p[["variant_key", "cell_type", "modality"]].assign(delta=p[f"pred_delta{k}"]))
    long = E.normalize_cell_type_column(pd.concat(parts, ignore_index=True))
    mod = long.groupby(["variant_key", "cell_type", "modality"])["delta"].mean().unstack("modality").dropna(subset=["accessibility", "histone"])
    score = ((mod["accessibility"] + mod["histone"]) / 2.0).rename("pred").reset_index()
    return E.load_sv_set(dataset).merge(score, on=["variant_key", "cell_type"], how="inner")


def main():
    rng = np.random.default_rng(SEED)
    met = pd.read_csv(E.SWEEP / "results/context_sweep_metrics.tsv", sep="\t")
    met = met[met["model"] == "alphagenome"]
    rows = []
    # ---- supplementary single-variant rho (Siraj)
    sv = {w: sv_units("siraj", w) for w in WIDTHS}
    for pop, flag in [("all pair variants in SV set", None), ("significant (emVar) subset", "is_sig")]:
        base = sv["16kb"] if flag is None else sv["16kb"][sv["16kb"][flag]]
        for w in WIDTHS:
            cur = sv[w] if flag is None else sv[w][sv[w][flag]]
            m = base.merge(cur[["variant_key", "cell_type", "pred"]], on=["variant_key", "cell_type"], suffixes=("_a", "_b"))
            y, pa, pb = m["experimental_effect"].to_numpy(), m["pred_a"].to_numpy(), m["pred_b"].to_numpy()
            vb = spearmanr(pb, y)[0]
            ref = met[(met.config == w) & (met.task == "T1_pair_variants(supplementary)") & (met.population == pop) & (met.dataset == "siraj")]["value"].iloc[0]
            assert abs(vb - ref) < 1e-9, (pop, w, vb, ref)
            idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
            d = np.array([spearmanr(pb[i], y[i])[0] - spearmanr(pa[i], y[i])[0] for i in idx])
            rows.append({"dataset": "siraj", "metric": f"single-variant rho, {pop}", "width": w, "value": vb, "n": len(y),
                         "delta_vs_16kb": vb - spearmanr(pa, y)[0], "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5)})
    # ---- Siraj T3 AP
    units = {}
    for w in WIDTHS:
        E.CURRENT.update(abell=E.ag_dir("abell", w), siraj=E.ag_dir("siraj", w))
        _, u = E.evaluate_config(w)
        units[w] = u["siraj_T3"].set_index("pkey")
    a = units["16kb"]
    for w in WIDTHS:
        b = units[w].loc[a.index]
        y, sa, sb = a["label"].to_numpy(bool), a["score"].to_numpy(float), b["score"].to_numpy(float)
        vb = average_precision_score(y, sb)
        ref = met[(met.config == w) & (met.task == "T3") & (met.metric == "ap") & (met.dataset == "siraj")]["value"].iloc[0]
        assert abs(vb - ref) < 1e-9, (w, vb, ref)
        d = []
        while len(d) < N_BOOT:
            i = rng.integers(0, len(y), size=len(y))
            if y[i].min() == y[i].max():
                continue
            d.append(average_precision_score(y[i], sb[i]) - average_precision_score(y[i], sa[i]))
        rows.append({"dataset": "siraj", "metric": "T3 AP", "width": w, "value": vb, "n": len(y), "delta_vs_16kb": vb - average_precision_score(y, sa),
                     "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5)})
    out = pd.DataFrame(rows)
    out.to_csv(E.SWEEP / "results/context_sweep_extra_delta_cis.tsv", sep="\t", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
