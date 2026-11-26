#!/usr/bin/env python
"""Table E1: zero-shot T2 Spearman rho between measured epsilon and the predicted interaction,
raw and partial given inter-variant distance (Siraj: 143 T2 pairs; Abell: 1,673 pairs).

Partial Spearman = Pearson correlation of the rank residuals after regressing each rank vector on
the rank of distance (equivalently, the first-order partial-correlation formula on ranks).

Runs on the released benchmark files only (data/benchmark/ + predictions/):
    python paper/analysis/scripts/37_table_e1_distance_partial.py [--out table_e1.tsv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from epistasis_bench import data as D  # noqa: E402

PAPER = {  # Table E1 as printed (3 decimals)
    "siraj": {"enformer": (0.190, 0.191), "borzoi": (0.274, 0.273), "alphagenome": (0.375, 0.375),
              "nt": (-0.180, -0.180), "evo2": (0.176, 0.174)},
    "abell": {"enformer": (0.021, 0.021), "borzoi": (-0.031, -0.031), "alphagenome": (0.020, 0.020),
              "nt": (-0.022, -0.020), "evo2": (-0.010, -0.010)},
}


def partial_spearman(x, y, z) -> float:
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    Z = np.c_[np.ones_like(rz), rz]
    resid = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]  # noqa: E731
    return float(pearsonr(resid(rx), resid(ry))[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rows = []
    for ds in ["siraj", "abell"]:
        if ds == "abell" and not D.abell_available():
            print("[skip] abell: run python scripts/rebuild_abell.py first")
            continue
        task, pred = D.load_pairs(ds), D.load_baseline_predictions(ds, "pairs")
        t2 = task["t2_target"].notna().to_numpy()
        y, dist = task.loc[t2, "t2_target"].to_numpy(float), task.loc[t2, "distance"].to_numpy(float)
        for m in D.MODELS:
            p = pred.loc[t2, f"{m}_zero_shot"].to_numpy(float)
            raw, part = float(spearmanr(y, p)[0]), partial_spearman(y, p, dist)
            exp = PAPER[ds][m]
            rows.append({"dataset": ds, "model": m, "n": int(t2.sum()), "raw": raw, "partial": part,
                         "matches_paper": bool(round(raw, 3) == exp[0] and round(part, 3) == exp[1])})
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    if a.out:
        df.to_csv(a.out, sep="\t", index=False)
    if not df["matches_paper"].all():
        sys.exit("some values differ from the printed Table E1")


if __name__ == "__main__":
    main()
