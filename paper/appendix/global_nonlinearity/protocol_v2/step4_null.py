#!/usr/bin/env python3
"""Noise-matched additive null for Step 4 (not in the protocol; the protocol calibrates Steps 3 and 5 this way but not 4).

Abell's haplotype noise is correlated with the eps contrast through ybar (median noise corr -0.50), so the Step-4 ridge can
predict eps from shared measurement noise rather than from activity-dependent biology. Null data = the protocol's own null
construction (Y_add = Y with eps removed, + noise: independent with se_h for 'protocol', N(0, Σ_unit) for 'exactcov'),
then ec.add_eps / ec.ridge_correct / R² exactly as Step 4. 50 replicates.
Output: results/step4_null_{dataset}_{variant}.tsv (one row per replicate x subset)
Usage: step4_null.py --dataset {siraj,abell} --variant {protocol,exactcov}
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
# Working directory for outputs: $PREDICTION_TABLES/global_nonlinearity/protocol_v2 (code stays in the repo).
WORK = Path(__import__("os").environ.get("PREDICTION_TABLES", str(Path(__import__("os").environ.get("PROJECT_ROOT", ".")) / "prediction_tables"))) / "global_nonlinearity" / "protocol_v2"
(WORK / "results").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
import epistasis_correction as ec  # noqa: E402
import run_steps as rs  # noqa: E402

N_NULL = 50


def r2_rows(df, rep):
    out = []
    for ct in ["all cell types"] + sorted(df.cell_type.unique()):
        sub = df if ct == "all cell types" else df[df.cell_type == ct]
        for subset, s in [("all", sub), ("T2", sub[sub.is_T2])]:
            if len(s) >= 3:
                out.append({"rep": rep, "cell_type": ct, "subset": subset, "n": len(s), "r2_oof": r2_score(s.eps, s.eps_global)})
    return out


def main(dataset, variant):
    rng = np.random.default_rng(777 + (variant == "exactcov") + 10 * (dataset == "abell"))
    df0, cov = rs.load(dataset)
    Y = df0[["y00", "y10", "y01", "y11"]].to_numpy()
    Y_add = Y - ((Y @ rs.C)[:, None] / 4) * rs.C
    SE = df0[["se00", "se10", "se01", "se11"]].to_numpy()
    L = np.linalg.cholesky(cov)
    rows = []
    obs = ec.ridge_correct(ec.add_eps(df0))
    rows += r2_rows(obs, "observed")
    for r in range(N_NULL):
        Yn = Y_add + (rs.draw(L, rng) if variant == "exactcov" else rng.normal(0, SE))
        d = df0.copy()
        d[["y00", "y10", "y01", "y11"]] = Yn
        d = ec.ridge_correct(ec.add_eps(d))
        rows += r2_rows(d, r)
        print(f"rep {r} done", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(WORK / "results" / f"step4_null_{dataset}_{variant}.tsv", sep="\t", index=False)
    o = t[t.rep == "observed"].set_index(["cell_type", "subset"])["r2_oof"]
    n = t[t.rep != "observed"].groupby(["cell_type", "subset"])["r2_oof"]
    s = pd.DataFrame({"observed": o, "null_mean": n.mean(), "null_95": n.quantile(0.95),
                      "p_null": t[t.rep != "observed"].merge(o.rename("o").reset_index(), on=["cell_type", "subset"])
                      .assign(ge=lambda x: x.r2_oof >= x.o).groupby(["cell_type", "subset"])["ge"].apply(lambda g: (1 + g.sum()) / (1 + len(g)))})
    print(s.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["siraj", "abell"])
    ap.add_argument("--variant", required=True, choices=["protocol", "exactcov"])
    a = ap.parse_args()
    main(a.dataset, a.variant)
