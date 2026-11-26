#!/usr/bin/env python3
"""Hypothesis for the K562 T2 exception: AlphaGenome predicts these loci as closed in K562, so its K562 epsilon is
mostly noise, while the episomal MPRA (no chromatin context) still shows the sequence-intrinsic interaction that
cell types where the locus is open capture better.

For every T2 pair x track cell type, take the reference-haplotype signal S00 of AlphaGenome's accessibility tracks
(DNase/ATAC; published log2(1+x) transform) and its |predicted epsilon|. Summaries:
  - median S00 per measured cell x track cell (are K562-measured loci predicted less accessible in K562 tracks?)
  - matched rho in high- vs low-accessibility halves (matched-cell S00), per measured cell
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

R = (_PT / "cross_cell_type_control")
ROOT = R.parent
spec = importlib.util.spec_from_file_location("c1", _Path(__file__).resolve().parent / "C1_cross_cell_type.py")
c1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c1)
CELLS = c1.CELLS
OUT = R / "results/diagnosis_k562"
pd.set_option("display.width", 250)


def main():
    lg, pf, sf, pairs, svs, gt, T1 = c1.load()
    t2 = c1.build_t2("alphagenome", pf, pairs, gt, lg, "acc_his")
    t2["complete"] = t2[[f"pred_{c}" for c in CELLS]].notna().all(axis=1)
    pid = pairs.drop_duplicates(["pkey", "cell_type"]).set_index(["pkey", "cell_type"])["pair_id"]
    want = {}
    for p in t2["pkey"]:
        for c in CELLS:
            if (p, c) in pid.index:
                want[(pid[(p, c)], c)] = p
    ids = {i for i, _ in want}
    path = ROOT / "pair_haplotype/zero_shot/siraj/alphagenome/raw_all_scored_tracks_pair_long.tsv.gz"
    parts = []
    for ch in pd.read_csv(path, sep="\t", usecols=["pair_id", "cell_type", "S00", "predicted_epsilon", "output_type"],
                          chunksize=2_000_000, low_memory=False):
        parts.append(ch[ch["pair_id"].isin(ids) & ch["output_type"].isin(["DNASE", "ATAC"])])
    lt = pd.concat(parts)
    lt["cell_type"] = lt["cell_type"].replace(c1.CT)
    lt["pkey"] = [want.get((i, c)) for i, c in zip(lt["pair_id"], lt["cell_type"])]
    a = lt.groupby(["pkey", "cell_type"]).agg(S00=("S00", "mean"), abs_eps=("predicted_epsilon", lambda x: x.abs().mean())).reset_index()
    S = a.pivot(index="pkey", columns="cell_type", values="S00")
    E = a.pivot(index="pkey", columns="cell_type", values="abs_eps")
    rows = []
    for c in CELLS:
        u = t2[(t2["meas_cell"] == c)]
        for c2 in CELLS:
            s = S.reindex(u["pkey"])[c2]
            e = E.reindex(u["pkey"])[c2]
            rows.append({"measured_cell": c, "track_cell": c2, "n": int(s.notna().sum()), "median_S00_acc": s.median(),
                         "median_abs_pred_eps_acc": e.median()})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "alphagenome_t2_locus_accessibility.tsv", sep="\t", index=False)
    print("median AlphaGenome accessibility S00 (log2 1+x) at T2 loci, rows = measured cell, cols = track cell")
    print(tab.pivot(index="measured_cell", columns="track_cell", values="median_S00_acc").round(2).to_string())
    print("\nmedian |predicted epsilon| (accessibility tracks)")
    print(tab.pivot(index="measured_cell", columns="track_cell", values="median_abs_pred_eps_acc").round(4).to_string())
    # K562-measured loci: K562 vs other cells' accessibility, paired
    k = t2[t2["meas_cell"] == "K562"]
    sk = S.reindex(k["pkey"])
    for c2 in ["HCT116", "HepG2", "SK-N-SH"]:
        x = sk[["K562", c2]].dropna()
        print(f"K562-measured loci: S00 K562 < {c2} in {(x['K562'] < x[c2]).mean():.0%} of {len(x)} pairs "
              f"(median diff {(x['K562'] - x[c2]).median():+.2f})")
    print("\nmatched rho by matched-cell accessibility half (all T2 pairs of each measured cell, not completeness-filtered)")
    for c in CELLS:
        u = t2[t2["meas_cell"] == c].copy()
        u["S00_matched"] = S.reindex(u["pkey"])[c].to_numpy()
        med = u["S00_matched"].median()
        hi, lo = u[u["S00_matched"] >= med], u[u["S00_matched"] < med]
        print(f"  {c:8s} n={len(u)}  high-access rho {spearmanr(hi['matched_pred'], hi['y'])[0]:+.2f} (n={len(hi)})  "
              f"low-access rho {spearmanr(lo['matched_pred'], lo['y'])[0]:+.2f} (n={len(lo)})  median S00 {med:.2f}")


if __name__ == "__main__":
    main()
