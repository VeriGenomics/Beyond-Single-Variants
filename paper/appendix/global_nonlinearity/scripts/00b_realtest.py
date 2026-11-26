#!/usr/bin/env python3
"""Fitter check on real data (Siraj anchored, fold-0 training units, GLS): restart agreement, convergence, timing."""
import time

import numpy as np
import pandas as pd

import lib_ge as ge
from lib_io import RES

d = pd.read_csv(RES / "stage1" / "siraj_anchored.tsv.gz", sep="\t", low_memory=False)
cov = np.load(RES / "stage1" / "noise_siraj_anchored.npz")["cov"]
Y = d[["y00", "y10", "y01", "y11"]].to_numpy()
tr = (d["outer_fold"] != 0).to_numpy()
W = ge.whitening(cov[tr], tr.sum())
for kind, kw in [("sigmoid", {}), ("ispline", {"lam": 1e-2, "n_knots": 5, "n_restarts": 2})]:
    t0 = time.time()
    f = ge.fit_link(kind, Y[tr], W, **kw)
    print(f"{kind}: loss={f['loss']:.2f} conv={f['converged']} spread={f['restart_loss_spread']:.3f} sec={time.time() - t0:.0f} "
          f"params={f['link'].params()}", flush=True)
    for r in f["restarts"]:
        print("   ", round(r["loss"], 3), r.get("n_iter"), r.get("scipy_success"), r.get("message", "")[:40], round(r.get("max_abs_proj_grad", np.nan), 4),
              r.get("inner_unconverged_units"), {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["params"].items() if k != "c"}, flush=True)
    h = ge.heldout(f["link"], Y[~tr])
    print(f"   held-out fold0: MSE_add={np.mean(h['eps_raw'] ** 2):.5f} MSE_global={np.mean(h['eps_residual'] ** 2):.5f} clipped={int(h['n_clipped'].sum())}", flush=True)
