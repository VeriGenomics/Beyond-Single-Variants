"""Global-epistasis model: additive latent effects + shared monotone link g.

Unit i, haplotypes (00,10,01,11): z = (c, c+a, c+b, c+a+b); y_h = g(z_h) + noise, noise ~ N(0, Sigma_i).
Fit: minimise sum_i || W_i (y_i - g(z_i)) ||^2 (+ smoothness penalty for the spline), W_i^T W_i = Sigma_i^{-1}
(or isotropic for the unweighted variant), jointly over link parameters and all (c_i, a_i, b_i), torch L-BFGS, float64.

Links
  linear  : g(z) = z                                           (additive null; held-out prediction = y10 + y01 - y00)
  sigmoid : g(z) = L + (U - L) * sigmoid(z), s = 1, t = 0 fixed (latent absorbs affine freedom); U - L capped
  ispline : g(z) = y_lo + (y_hi - y_lo) F(z), F monotone, F(0) = 0, F(1) = 1, F' = sum_k c_k B_k (degree-1 B-splines on
            equally spaced interior knots, c_k > 0) => F is a quadratic I-spline; linear extrapolation outside [0,1];
            y_lo / y_hi = 1st / 99th percentile of training activities fix the latent location/scale; penalty
            lam * n * sum (c_{k+1} - c_k)^2 shrinks towards the linear link (c constant).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
MIX = torch.tensor([[1., 0., 0.], [1., 1., 0.], [1., 0., 1.], [1., 1., 1.]])   # (c,a,b) -> (z00,z10,z01,z11)
CONTRAST = np.array([1., -1., -1., 1.])


# ----------------------------------------------------------------------------------------------------------- links
class LinearLink:
    kind = "linear"

    def params(self):
        return {}

    def g_np(self, z):
        return np.asarray(z, float)

    def ginv_np(self, y, delta=None):
        y = np.asarray(y, float)
        return y.copy(), np.zeros(y.shape, bool)


class SigmoidLink:
    kind = "sigmoid"

    def __init__(self, L, U):
        self.L, self.U = float(L), float(U)

    def params(self):
        return {"L": self.L, "U": self.U}

    def g_np(self, z):
        return self.L + (self.U - self.L) / (1.0 + np.exp(-np.asarray(z, float)))

    def ginv_np(self, y, delta=1e-3):
        """delta = clipping margin as a fraction of (U - L)."""
        y = np.asarray(y, float)
        span = self.U - self.L
        lo, hi = self.L + delta * span, self.U - delta * span
        clipped = (y < lo) | (y > hi)
        yc = np.clip(y, lo, hi)
        return np.log((yc - self.L) / (self.U - yc)), clipped


def _hat_integrals(z, knots):
    """Integral from 0 to z of degree-1 B-splines with knot vector [0,0,k1..kK,1,1] (n_basis = K+2). z in [0,1]."""
    t = np.concatenate([[0.0], knots, [1.0]])            # breakpoints, length K+2
    nb = len(t)
    z = np.asarray(z, float)[..., None]
    out = np.zeros(z.shape[:-1] + (nb,))
    for k in range(nb):
        left = t[k - 1] if k > 0 else t[0]
        mid = t[k]
        right = t[k + 1] if k < nb - 1 else t[-1]
        zz = z[..., 0]
        val = np.zeros_like(zz)
        if mid > left:   # rising part
            u = np.clip(zz, left, mid)
            val += (u - left) ** 2 / (2 * (mid - left))
        if right > mid:  # falling part
            u = np.clip(zz, mid, right)
            val += (u - mid) - (u - mid) ** 2 / (2 * (right - mid))
        out[..., k] = val
    return out, t


def _hat_values(z, t):
    """Degree-1 B-spline (hat) values at z in [0,1] for breakpoints t."""
    nb = len(t)
    z = np.asarray(z, float)
    out = np.zeros(z.shape + (nb,))
    for k in range(nb):
        left = t[k - 1] if k > 0 else t[0]
        mid = t[k]
        right = t[k + 1] if k < nb - 1 else t[-1]
        v = np.zeros_like(z)
        if mid > left:
            m = (z >= left) & (z <= mid)
            v[m] = (z[m] - left) / (mid - left)
        if right > mid:
            m = (z >= mid) & (z <= right)
            v[m] = np.maximum(v[m], (right - z[m]) / (right - mid))
        if k == 0:
            v[z == t[0]] = 1.0
        if k == nb - 1:
            v[z == t[-1]] = 1.0
        out[..., k] = v
    return out


class ISplineLink:
    kind = "ispline"

    def __init__(self, n_knots, y_lo, y_hi, c=None):
        self.n_knots = int(n_knots)
        self.knots = np.linspace(0, 1, self.n_knots + 2)[1:-1]
        _, self.t = _hat_integrals(np.array([0.0]), self.knots)
        self.nb = len(self.t)
        self.area = _hat_integrals(np.array([1.0]), self.knots)[0][0]       # integral of each basis over [0,1]
        self.y_lo, self.y_hi = float(y_lo), float(y_hi)
        self.c = np.ones(self.nb) if c is None else np.asarray(c, float)     # normalised slopes (F(1) = 1)
        self.zlo, self.zhi = None, None        # latent range of training data (+margin); inverse clips outside it

    def params(self):
        return {"n_knots": self.n_knots, "y_lo": self.y_lo, "y_hi": self.y_hi, "c": self.c.tolist(), "zlo": self.zlo, "zhi": self.zhi}

    def F_np(self, z):
        z = np.asarray(z, float)
        zi = np.clip(z, 0, 1)
        I, _ = _hat_integrals(zi, self.knots)
        F = I @ self.c
        F = np.where(z < 0, self.c[0] * z, F)
        F = np.where(z > 1, 1.0 + self.c[-1] * (z - 1), F)
        return F

    def g_np(self, z):
        return self.y_lo + (self.y_hi - self.y_lo) * self.F_np(z)

    def ginv_np(self, y, delta=None):
        y = np.asarray(y, float)
        f = (y - self.y_lo) / (self.y_hi - self.y_lo)
        z = np.empty_like(f)
        lo, hi = f < 0, f > 1
        z[lo] = f[lo] / self.c[0]
        z[hi] = 1 + (f[hi] - 1) / self.c[-1]
        mid = ~(lo | hi)
        a, b = np.zeros(mid.sum()), np.ones(mid.sum())
        tgt = f[mid]
        for _ in range(60):
            m = 0.5 * (a + b)
            below = self.F_np(m) < tgt
            a = np.where(below, m, a)
            b = np.where(below, b, m)
        z[mid] = 0.5 * (a + b)
        clipped = np.zeros(y.shape, bool)
        if self.zlo is not None:
            clipped = (z < self.zlo) | (z > self.zhi)
            z = np.clip(z, self.zlo, self.zhi)
        return z, clipped


# ----------------------------------------------------------------------------------------------- torch forward maps
def _sig_forward(theta, cap):
    L = theta[0]
    beta = cap - torch.nn.functional.softplus(cap - theta[1])
    U = L + torch.exp(beta)
    return L, U


def _ispline_torch_parts(link: ISplineLink):
    return torch.tensor(link.area)


C_FLOOR = 0.05   # minimum slope relative to the linear link's slope (keeps g strictly invertible)


def _ispline_c(theta, area_t):
    c = torch.nn.functional.softplus(theta)
    c = c / (c * area_t).sum()
    c = C_FLOOR + (1 - C_FLOOR) * c          # still integrates to 1 over [0,1]; slopes >= C_FLOOR
    return c


def _ispline_g_torch(z, c, link: ISplineLink, t_t):
    """Vectorised torch I-spline forward on arbitrary z (linear tails)."""
    zi = torch.clamp(z, 0.0, 1.0)
    nb = len(link.t)
    I = []
    for k in range(nb):
        left = t_t[k - 1] if k > 0 else t_t[0]
        mid = t_t[k]
        right = t_t[k + 1] if k < nb - 1 else t_t[-1]
        val = torch.zeros_like(zi)
        if float(mid - left) > 0:
            u = torch.minimum(torch.maximum(zi, left), mid)
            val = val + (u - left) ** 2 / (2 * (mid - left))
        if float(right - mid) > 0:
            u = torch.minimum(torch.maximum(zi, mid), right)
            val = val + (u - mid) - (u - mid) ** 2 / (2 * (right - mid))
        I.append(val)
    I = torch.stack(I, -1)
    F = I @ c
    F = torch.where(z < 0, c[0] * z, F)
    F = torch.where(z > 1, 1.0 + c[-1] * (z - 1), F)
    return link.y_lo + (link.y_hi - link.y_lo) * F


# --------------------------------------------------------------------------------------------------------- fitting
def whitening(cov: np.ndarray | None, n: int, iso_scale: float = 1.0) -> torch.Tensor:
    """Return W (n,4,4) with W^T W = Sigma^{-1}; isotropic (unweighted) if cov is None."""
    if cov is None:
        return torch.eye(4).expand(n, 4, 4) / iso_scale
    S = torch.tensor(cov) + 1e-8 * torch.eye(4)
    Linv = torch.linalg.cholesky(torch.linalg.inv(S))       # Sigma^{-1} = L L^T  ->  W = L^T
    return Linv.transpose(-1, -2).contiguous()


def _latent_init(link, Y):
    Z, _ = link.ginv_np(Y, 1e-2) if link.kind == "sigmoid" else link.ginv_np(Y)
    c = Z[:, 0]
    a = Z[:, 1] - Z[:, 0]
    b = Z[:, 2] - Z[:, 0]
    return np.stack([c, a, b], 1)


class _Profile:
    """Profile objective over link parameters phi; latent (c,a,b) per unit solved by batched Levenberg-Marquardt.

    By the envelope theorem the gradient of the profiled loss w.r.t. phi equals the partial gradient at the inner optimum,
    computed with torch autograd at fixed latent values."""

    def __init__(self, kind, Y, W, lam, link0=None, cap=None, zclip=40.0):
        self.kind, self.lam, self.cap, self.zclip = kind, lam, cap, zclip
        self.Y = torch.tensor(Y)
        self.W = W
        self.n = len(Y)
        self.link0 = link0
        if kind == "ispline":
            self.area_t = torch.tensor(link0.area)
            self.t_t = torch.tensor(link0.t)
        self.lat = None
        self.inner_max_grad = np.nan
        self.inner_unconverged = 0

    def g(self, Z, phi):
        if self.kind == "sigmoid":
            L, U = _sig_forward(phi, self.cap)
            return L + (U - L) * torch.sigmoid(Z)
        c = _ispline_c(phi, self.area_t)
        return _ispline_g_torch(Z, c, self.link0, self.t_t)

    def penalty(self, phi):
        if self.kind == "ispline":
            c = _ispline_c(phi, self.area_t)
            return self.lam * self.n * ((c[1:] - c[:-1]) ** 2).sum()
        return torch.zeros(())

    def link_np(self, phi):
        phi = torch.as_tensor(phi)
        if self.kind == "sigmoid":
            L, U = _sig_forward(phi, self.cap)
            return SigmoidLink(float(L), float(U))
        return ISplineLink(self.link0.n_knots, self.link0.y_lo, self.link0.y_hi, _ispline_c(phi, self.area_t).numpy())

    def unit_loss(self, lat, phi):
        r = torch.einsum("nij,nj->ni", self.W, self.Y - self.g(lat @ MIX.T, phi))
        return (r ** 2).sum(1)

    def inner(self, phi, n_iter=300):
        """Deterministic inner solve: every evaluation starts from the inverse-link initialisation of the current phi
        (never a warm start), so the profiled objective is a function of phi alone (smooth up to the LM tolerance)."""
        phi = torch.as_tensor(phi).detach()
        lat = torch.tensor(_latent_init(self.link_np(phi), self.Y.numpy()))
        with torch.no_grad():
            cur = self.unit_loss(lat, phi)
        mu = torch.full((self.n,), 1e-3)
        stall = 0
        for _ in range(n_iter):
            Z = (lat @ MIX.T).clone().requires_grad_(True)
            G = self.g(Z, phi)
            gp = torch.autograd.grad(G.sum(), Z)[0].detach()            # elementwise g'(z)
            G = G.detach()
            r = torch.einsum("nij,nj->ni", self.W, self.Y - G)          # residual
            J = -torch.einsum("nij,nj,jk->nik", self.W, gp, MIX)          # d r / d lat
            JtJ = J.transpose(1, 2) @ J
            Jtr = torch.einsum("nki,nk->ni", J, r)
            A = JtJ + (mu[:, None, None] * (torch.diagonal(JtJ, dim1=1, dim2=2).unsqueeze(-1) * torch.eye(3) + 1e-9 * torch.eye(3)))
            step = -torch.linalg.solve(A, Jtr.unsqueeze(-1)).squeeze(-1)
            new = lat + step
            nz = new @ MIX.T
            new = torch.where((nz.abs() > self.zclip).any(1, keepdim=True), lat + 0.5 * step, new)
            with torch.no_grad():
                nl = self.unit_loss(new, phi)
            acc = nl <= cur
            prev_tot = float(cur.sum())
            lat = torch.where(acc[:, None], new, lat)
            cur = torch.where(acc, nl, cur)
            mu = torch.where(acc, mu * 0.3, mu * 10.0).clamp(1e-10, 1e10)
            stall = stall + 1 if (prev_tot - float(cur.sum())) < 1e-13 * max(1.0, prev_tot) else 0
            if float(Jtr.abs().max()) < 1e-9 or stall >= 5:
                break
        self.inner_max_grad = float(Jtr.abs().max())
        self.inner_unconverged = int((Jtr.abs().max(1).values > 1e-5).sum())
        self.lat = lat.detach()
        return self.lat

    def fun_grad(self, phi_np):
        phi = torch.tensor(phi_np)
        lat = self.inner(phi)
        phi_g = phi.clone().requires_grad_(True)
        tot = self.unit_loss(lat, phi_g).sum() + self.penalty(phi_g)
        g, = torch.autograd.grad(tot, phi_g)
        return float(tot), g.numpy().astype(float)


def fit_link(kind: str, Y: np.ndarray, W: torch.Tensor, lam: float = 0.0, n_knots: int = 4, max_iter: int = 500,
             n_restarts: int = 4, cap_factor: float = 50.0, seed: int = 0) -> dict:
    """Shared link + per-unit additive latent effects, profile likelihood. Returns dict with link object + diagnostics."""
    from scipy.optimize import minimize
    Y = np.asarray(Y, float)
    n = len(Y)
    Yt = torch.tensor(Y)
    rng = np.random.default_rng(seed)
    ymin, ymax = float(np.nanmin(Y)), float(np.nanmax(Y))
    rngy = ymax - ymin
    t0 = time.time()
    if kind == "linear":
        A = torch.einsum("nij,jk->nik", W, MIX)
        bw = torch.einsum("nij,nj->ni", W, Yt)
        sol = torch.linalg.lstsq(A, bw.unsqueeze(-1)).solution.squeeze(-1)
        r = bw - torch.einsum("nij,nj->ni", A, sol)
        loss = float((r ** 2).sum())
        return {"link": LinearLink(), "loss": loss, "data_loss": loss, "converged": True, "n_iter": 0, "latent": sol.numpy(),
                "restarts": [], "restart_loss_spread": 0.0, "seconds": time.time() - t0, "at_span_cap": False}
    if kind == "sigmoid":
        cap = math.log(cap_factor * rngy)
        margins = [0.05, 0.3, 1.5, 8.0][:n_restarts]
        inits = [np.array([ymin - m * rngy, math.log((ymax + m * rngy) - (ymin - m * rngy))]) for m in margins]
        bounds = [(ymin - cap_factor * rngy, ymax), (math.log(1e-3 * rngy), cap)]
        link0 = None
    else:
        cap = None
        link0 = ISplineLink(n_knots, np.nanquantile(Y, 0.01), np.nanquantile(Y, 0.99))
        inits = [np.full(link0.nb, math.log(math.e - 1))]
        for _ in range(max(0, n_restarts - 1)):
            inits.append(math.log(math.e - 1) + rng.normal(0, 0.7, link0.nb))
        bounds = [(-12.0, 8.0)] * link0.nb
    best, restarts = None, []
    for init in inits:
        prof = _Profile(kind, Y, W, lam, link0=link0, cap=cap)
        try:
            if kind == "sigmoid":   # 2 parameters: derivative-free on the deterministic profile (L free; span capped smoothly)
                res = minimize(lambda x: prof.fun_grad(x)[0], init, method="Nelder-Mead",
                               options={"xatol": 1e-5, "fatol": 1e-7, "maxfev": 800, "adaptive": False,
                                        "initial_simplex": np.array([init, init + [0.1 * rngy, 0], init + [0, 0.3]])})
            else:
                res = minimize(prof.fun_grad, init, jac=True, method="L-BFGS-B", bounds=bounds,
                               options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-7})
            tot, grad = prof.fun_grad(res.x)
        except Exception as e:
            restarts.append({"init": init.tolist(), "loss": float("nan"), "error": repr(e)})
            continue
        lk = prof.link_np(res.x)
        with torch.no_grad():
            dl = float(prof.unit_loss(prof.lat, torch.tensor(res.x)).sum())
        at_cap = bool(kind == "sigmoid" and res.x[1] > cap - 0.05)
        pg = np.abs(grad)
        if kind == "sigmoid":   # projected gradient: ignore components pushing against an active bound
            for j, (lo, hi) in enumerate(bounds):
                if (res.x[j] >= hi - 1e-6 and grad[j] < 0) or (res.x[j] <= lo + 1e-6 and grad[j] > 0):
                    pg[j] = 0.0
        rec = {"init": init.tolist(), "loss": tot, "data_loss": dl, "n_iter": int(res.nit), "scipy_success": bool(res.success),
               "message": str(res.message), "max_abs_proj_grad": float(pg.max()), "inner_max_grad": prof.inner_max_grad,
               "inner_unconverged_units": prof.inner_unconverged, "params": lk.params(), "at_span_cap": at_cap}
        restarts.append(rec)
        if np.isfinite(tot) and (best is None or tot < best["loss"]):
            best = dict(rec, link=lk, latent=prof.lat.numpy().copy())
    if best is None:
        raise RuntimeError(f"all restarts failed for {kind}")
    losses = np.array([r["loss"] for r in restarts if np.isfinite(r.get("loss", np.nan))])
    best["restarts"] = [{k: v for k, v in r.items()} for r in restarts]
    best["restart_loss_spread"] = float(losses.max() - losses.min()) if len(losses) > 1 else 0.0
    # converged: outer optimiser success, small (projected) envelope gradient relative to the per-unit loss scale,
    # and <= 0.1% of units with an inner LM gradient above tolerance (saturated units approach their limit slowly)
    best["converged"] = bool(best["scipy_success"] and best["max_abs_proj_grad"] < 0.05 * max(1.0, best["loss"] / n) * np.sqrt(n)
                             and best["inner_unconverged_units"] <= max(1, 0.001 * n))
    if kind == "ispline":
        Zt = best["latent"] @ MIX.numpy().T
        span = float(Zt.max() - Zt.min())
        best["link"].zlo, best["link"].zhi = float(Zt.min() - 0.05 * span), float(Zt.max() + 0.05 * span)
        best["params"] = best["link"].params()
    best["seconds"] = time.time() - t0
    return best


# ------------------------------------------------------------------------------------------------------ prediction
def heldout(link, Y: np.ndarray, delta: float = 1e-3) -> dict:
    """Held-out prediction of y11 from (y00,y10,y01) and reporter-/latent-scale decomposition."""
    Y = np.asarray(Y, float)
    Z, clip = link.ginv_np(Y, delta) if link.kind == "sigmoid" else link.ginv_np(Y)
    yhat = link.g_np(Z[:, 1] + Z[:, 2] - Z[:, 0])
    yadd = Y[:, 1] + Y[:, 2] - Y[:, 0]
    eps_raw = Y[:, 3] - yadd
    eps_global = yhat - yadd
    out = {"yhat11_global": yhat, "yhat11_add": yadd, "eps_raw": eps_raw, "eps_global": eps_global,
           "eps_residual": Y[:, 3] - yhat, "eps_latent": Z @ CONTRAST,
           "n_clipped": clip.sum(1), "clipped_any3": clip[:, :3].any(1), "clipped_11": clip[:, 3]}
    assert np.allclose(out["eps_global"] + out["eps_residual"], eps_raw, atol=1e-9)
    if link.kind == "sigmoid":
        span = link.U - link.L
        out["dist_to_bound_frac"] = np.minimum(Y - link.L, link.U - Y).min(1) / span
    return out


class _FixedProfile(_Profile):
    """Per-unit LM solve of (c,a,b) under a FIXED, already-fitted link (held-out profile evaluation)."""

    def __init__(self, link, Y, W):
        super().__init__("fixed", Y, W, 0.0)
        self.link = link
        if link.kind == "ispline":
            self.c_t = torch.tensor(link.c)
            self.t_t = torch.tensor(link.t)

    def g(self, Z, phi):
        if self.link.kind == "sigmoid":
            return self.link.L + (self.link.U - self.link.L) * torch.sigmoid(Z)
        if self.link.kind == "ispline":
            return _ispline_g_torch(Z, self.c_t, self.link, self.t_t)
        return Z

    def link_np(self, phi):
        lk = self.link
        if lk.kind == "ispline":       # init without the training-range clipping
            lk = ISplineLink(lk.n_knots, lk.y_lo, lk.y_hi, lk.c)
        return lk


def heldout_profile(link, Y: np.ndarray, W: torch.Tensor) -> dict:
    """Held-out goodness of fit with g frozen: per unit, min over (c,a,b) of ||W (y - g(c, c+a, c+b, c+a+b))||^2 using all four
    haplotypes (no inversion of noisy activities). Linear link = GLS additive fit. Also the profile decomposition
    eps_global_prof = contrast of the fitted g(z) (uses y11 only through the unit's additive location)."""
    Y = np.asarray(Y, float)
    if link.kind == "linear":
        A = torch.einsum("nij,jk->nik", W, MIX)
        bw = torch.einsum("nij,nj->ni", W, torch.tensor(Y))
        sol = torch.linalg.lstsq(A, bw.unsqueeze(-1)).solution.squeeze(-1)
        r = bw - torch.einsum("nij,nj->ni", A, sol)
        return {"loss": (r ** 2).sum(1).numpy(), "eps_global_prof": np.zeros(len(Y)), "inner_unconverged": 0}
    fp = _FixedProfile(link, Y, W)
    lat = fp.inner(torch.zeros(1))
    with torch.no_grad():
        loss = fp.unit_loss(lat, None).numpy()
        G = fp.g(lat @ MIX.T, None).numpy()
    return {"loss": loss, "eps_global_prof": G @ CONTRAST, "inner_unconverged": fp.inner_unconverged}


def link_from_params(kind, prm):
    if kind == "linear":
        return LinearLink()
    if kind == "sigmoid":
        return SigmoidLink(prm["L"], prm["U"])
    lk = ISplineLink(prm["n_knots"], prm["y_lo"], prm["y_hi"], np.array(prm["c"]))
    lk.zlo, lk.zhi = prm.get("zlo"), prm.get("zhi")
    return lk
