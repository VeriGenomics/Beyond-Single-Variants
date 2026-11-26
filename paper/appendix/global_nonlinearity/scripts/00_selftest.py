#!/usr/bin/env python3
"""Self-test of lib_ge on synthetic data (known sigmoid link and linear link). Prints recovery, timing, identity checks."""
import time

import numpy as np

import lib_ge as ge


def sim(n, link, seed, noise=0.15):
    rng = np.random.default_rng(seed)
    c = rng.normal(0, 1.2, n)
    a = rng.normal(0, 0.6, n)
    b = rng.normal(0, 0.6, n)
    Z = np.stack([c, c + a, c + b, c + a + b], 1)
    Y = link.g_np(Z) + rng.normal(0, noise, Z.shape)
    return Y


for n in [1000, 8000]:
    true = ge.SigmoidLink(-1.0, 6.0)
    Y = sim(n, true, 1)
    W = ge.whitening(None, n, 0.15)
    for kind, kw in [("linear", {}), ("sigmoid", {}), ("ispline", {"lam": 1e-3, "n_knots": 4})]:
        t0 = time.time()
        f = ge.fit_link(kind, Y, W, **kw)
        h = ge.heldout(f["link"], Y)
        mse_add = np.mean((Y[:, 3] - h["yhat11_add"]) ** 2)
        mse_g = np.mean((Y[:, 3] - h["yhat11_global"]) ** 2)
        print(f"n={n} truth=sigmoid(-1,6) fit={kind}: params={ {k: (np.round(v, 3) if not isinstance(v, list) else np.round(v, 2).tolist()) for k, v in f['link'].params().items()} } "
              f"loss={f['loss']:.1f} iters={f['n_iter']} conv={f['converged']} spread={f.get('restart_loss_spread', 0):.3g} "
              f"sec={time.time() - t0:.1f} MSE_add={mse_add:.4f} MSE_global={mse_g:.4f} clipped={h['n_clipped'].sum()}", flush=True)
    # inverse accuracy
    for lk in [ge.SigmoidLink(-1, 6), ge.ISplineLink(4, -1, 6, np.array([0.5, 1.5, 1.2, 0.8, 0.6, 1.0]) / 1.0)]:
        if lk.kind == "ispline":
            lk.c = lk.c / (lk.c * lk.area).sum()
        z = np.linspace(-3, 3, 101)
        zz, _ = lk.ginv_np(lk.g_np(z), 1e-9) if lk.kind == "sigmoid" else lk.ginv_np(lk.g_np(z))
        print(f"inverse max err {lk.kind}: {np.abs(zz - z).max():.2e}")

# linear truth: sigmoid/spline should not find strong curvature
Y = sim(8000, ge.LinearLink(), 2, noise=0.15)
W = ge.whitening(None, len(Y), 0.15)
for kind, kw in [("sigmoid", {}), ("ispline", {"lam": 1e-3, "n_knots": 4})]:
    f = ge.fit_link(kind, Y, W, **kw)
    h = ge.heldout(f["link"], Y)
    print(f"truth=linear fit={kind}: params={f['link'].params()} at_cap={f.get('at_span_cap')} "
          f"MSE_add={np.mean(h['eps_raw']**2):.4f} MSE_global={np.mean(h['eps_residual']**2):.4f}", flush=True)
