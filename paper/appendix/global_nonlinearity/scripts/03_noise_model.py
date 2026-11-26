#!/usr/bin/env python3
"""Stage 1c: per-unit 4x4 measurement covariance for each representation (used for GLS weights, simulations, bootstraps).

Replicate halves (02) show that the four haplotype activities have positively correlated noise (median r ~ 0.25) and that the
anchored construction r + d_h behaves like the count-level l_h (the REF anchor and the skews share REF counts), so the
SE-only shared-REF model written in 01 (anchor independent of skews) is not used.
  R_ct     : pooled (median over units) count-level noise correlation matrix per cell type
  anchored : Sigma_i = kappa_i * S_i R_ct S_i, S_i = count-level SDs of unit i, kappa_i chosen so that
             c' Sigma_i c = (Siraj int_log2Skew_meta_SE)^2, c = (1,-1,-1,1)  -> eps keeps Siraj's own SE
  log2fc   : Sigma_i = D_i R_ct D_i, D_i = Siraj log2FC_meta SEs
Abell: no replicate data for haplotypes -> shared-REF model from 01 (documented limitation).
Output: results/stage1/noise_<table>.npz (keys, cov), results/stage1/noise_model_summary.tsv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lib_io import HAPS, RES

OUT = RES / "stage1"
C = np.array([1., -1., -1., 1.])


def cov_from_cols(d):
    n = len(d)
    S = np.zeros((n, 4, 4))
    for i, a in enumerate(HAPS):
        for j, b in enumerate(HAPS):
            col = f"cov_{a}_{b}" if j >= i else f"cov_{b}_{a}"
            S[:, i, j] = d[col].to_numpy()
    return S


def main():
    rh = np.load(OUT / "replicate_halves.npz")
    keys = rh["keys"]
    covc = rh["cov_full"]
    an = pd.read_csv(OUT / "siraj_anchored.tsv.gz", sep="\t", low_memory=False)
    fc = pd.read_csv(OUT / "siraj_log2fc.tsv.gz", sep="\t", low_memory=False)
    pos = pd.Series(np.arange(len(keys)), index=keys)
    idx = pos.loc[an["unit_id"]].to_numpy()
    covc = covc[idx]
    sd = np.sqrt(np.einsum("kii->ki", covc))
    corr = covc / (sd[:, :, None] * sd[:, None, :])
    rows = []
    Rct = {}
    for ct in sorted(an["cell_type"].unique()):
        m = (an["cell_type"] == ct).to_numpy()
        R = np.nanmedian(corr[m], axis=0)
        R = (R + R.T) / 2
        np.fill_diagonal(R, 1.0)
        Rct[ct] = R
        iu = np.triu_indices(4, 1)
        rows.append({"cell_type": ct, "n": int(m.sum()), "median_offdiag_corr": float(np.median(R[iu])),
                     "min_offdiag": float(R[iu].min()), "max_offdiag": float(R[iu].max()),
                     "iqr_unit_corr_00_11": float(np.subtract(*np.nanpercentile(corr[m][:, 0, 3], [75, 25])))})
    Rm = np.stack([Rct[c] for c in an["cell_type"]])
    # anchored
    Sa = sd[:, :, None] * Rm * sd[:, None, :]
    kappa = an["se_int"].to_numpy() ** 2 / np.einsum("i,kij,j->k", C, Sa, C)
    Sa = Sa * kappa[:, None, None]
    # log2fc
    D = fc[[f"fc_se_{h}" for h in HAPS]].to_numpy()
    Sf = D[:, :, None] * Rm * D[:, None, :]
    se_eps_fc = np.sqrt(np.einsum("i,kij,j->k", C, Sf, C))
    for name, S in [("siraj_anchored", Sa), ("siraj_log2fc", Sf)]:
        ev = np.linalg.eigvalsh(S)
        assert (ev > 0).all(), f"{name}: non-PD covariance"
        np.savez_compressed(OUT / f"noise_{name}.npz", keys=an["unit_id"].to_numpy().astype(str), cov=S)
    for name in ["abell_anchored", "abell_anchored_sumcoded"]:
        d = pd.read_csv(OUT / f"{name}.tsv.gz", sep="\t", low_memory=False)
        S = cov_from_cols(d)
        np.savez_compressed(OUT / f"noise_{name}.npz", keys=d["unit_id"].to_numpy().astype(str), cov=S)
    summ = pd.DataFrame(rows)
    extra = pd.DataFrame([
        {"cell_type": "ALL", "n": len(an), "median_offdiag_corr": np.nan, "min_offdiag": np.nan, "max_offdiag": np.nan,
         "iqr_unit_corr_00_11": np.nan,
         "median_kappa_anchored": float(np.median(kappa)),
         "median_SE_y00_anchored_over_Siraj_FC_SE": float(np.median(np.sqrt(Sa[:, 0, 0]) / an["fc_se_00"].to_numpy())),
         "median_SE_eps_log2fc_over_Siraj_int_SE": float(np.median(se_eps_fc / an["se_int"].to_numpy()))}])
    summ = pd.concat([summ, extra], ignore_index=True)
    summ.to_csv(OUT / "noise_model_summary.tsv", sep="\t", index=False)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
