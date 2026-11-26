#!/usr/bin/env python3
"""Stage 1b: count-level per-haplotype activities from ENCODE replicate counts (Siraj libraries), all benchmark units.

Extends conditional_marginal_accuracy/v2_rigorous/D2 (estimator validated there, r = 0.998 vs Siraj skews) from 3 contrasts on
7k units to the 4 ABSOLUTE haplotype activities l_h = log2(mean norm RNA + .5) - log2(mean norm DNA + .5) on all units.
Per window: l_h for h in (00,10,01,11) using the same oligo-name mapping and DESeq2-style size factors as appendix/siraj_replicates/scripts/05_replicate_split_half.py.
Per unit (pair x cell): inverse-variance weighted mean over windows with FIXED weights 1/int_log2SkewSE^2 (same weights for all 4
haplotypes, so contrasts are consistent), full data and 50 random balanced replicate halves (RNA and DNA replicates both split).
Noise covariance of the full-data unit estimate: Sigma_full = f_half * Cov_s(A_s - B_s) / 2 (half = fraction f_half of replicates).
Count-level estimates are a THIRD estimator (neither Siraj skew-meta nor FC-meta); used for noise-aware checks only.
Outputs: results/stage1/replicate_halves.npz, results/stage1/replicate_validation.tsv
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from lib_io import CFG, CT_CANON, HAPS, RES, SEED, SIRAJ_HAP_COL, hg19_key, load_mod, p

OUT = RES / "stage1"
N_SPLIT = int(CFG["replicate_halves"]["n_split"])
r5 = load_mod("r5", p("replicate_split_half"))


def main():
    an = pd.read_csv(OUT / "siraj_anchored.tsv.gz", sep="\t", low_memory=False)
    keys = set(an["unit_id"])
    man = pd.read_csv(p("encode_manifest"), sep="\t")
    wu = pd.read_csv(p("siraj_window_units"), sep="\t")
    wu["cell_type"] = wu["cell_type"].map(CT_CANON)
    wu["key"] = hg19_key(wu["v1"]) + "|" + hg19_key(wu["v2"]) + "|" + wu["cell_type"]
    wu = wu[wu["key"].isin(keys)].copy()
    print(f"windows for benchmark units: {len(wu)}; units with >=1 window: {wu['key'].nunique()} / {len(keys)}", flush=True)

    def file_for(lib, ct):
        cl = {v: k for k, v in r5.CTL.items()}[ct]
        key = "OL41_42" if (lib in ("OL41", "OL42") and ct == "K562") else lib
        m = man[(man["library"] == key) & (man["cell_type"] == cl)]
        return None if m.empty else str(p("encode_counts_dir") / f"{key}_{cl}_{m['file_accession'].iloc[0]}.oligo_counts.tsv.gz")

    wu["file"] = [file_for(l, c) for l, c in zip(wu["library"], wu["cell_type"])]
    wu = wu[wu["file"].notna()]
    wu = wu.sort_values("plasmid_sqrt_sum", ascending=False).drop_duplicates(["construct", "cell_type", "file"]).reset_index(drop=True)
    nW = len(wu)
    full = np.full((4, nW), np.nan)
    A = np.full((N_SPLIT, 4, nW), np.nan)
    B = np.full((N_SPLIT, 4, nW), np.nan)
    frac = np.full(nW, np.nan)
    hapname = [SIRAJ_HAP_COL[h] for h in HAPS]
    for f in sorted(set(wu["file"])):
        M, nd, nr, names = r5.load_counts(Path(f))
        rows = wu.index[wu["file"] == f].to_numpy()
        idx = np.full((len(rows), 4), -1)
        for j, (_, r) in enumerate(wu.loc[rows].iterrows()):
            for k, hap in enumerate(hapname):
                idx[j, k] = names.get(r5.oligo_name(r, hap), -1)
        ok = (idx >= 0).all(axis=1)
        ii = idx[ok]
        dcols, rcols = np.arange(nd), np.arange(nd, nd + nr)

        def haps(ds, rs):
            l = r5.lfc(M, ds, rs)
            out = np.full((4, len(rows)), np.nan)
            for k in range(4):
                out[k, ok] = l[ii[:, k]]
            return out

        full[:, rows] = haps(dcols, rcols)
        hd, hr = nd // 2, nr // 2
        frac[rows] = 0.5 * (hr / nr + hd / nd)
        frng = np.random.default_rng(SEED + zlib.crc32(Path(f).name.encode()))
        for s in range(N_SPLIT):
            pdn, prn = frng.permutation(dcols), frng.permutation(rcols)
            A[s][:, rows] = haps(pdn[:hd], prn[:hr])
            B[s][:, rows] = haps(pdn[hd:2 * hd], prn[hr:2 * hr])
        print(f"{Path(f).name}: windows={len(rows)} mapped={int(ok.sum())} DNA={nd} RNA={nr}", flush=True)

    w = 1.0 / wu["int_log2SkewSE"].to_numpy() ** 2
    kc, ku = pd.factorize(wu["key"])
    K = len(ku)

    def meta(x):
        x = np.asarray(x)
        good = np.isfinite(x).all(axis=-2, keepdims=True) & np.isfinite(x)   # require all 4 haplotypes in a window
        good = np.broadcast_to(good.all(axis=-2, keepdims=True), x.shape)
        xw = np.where(good, x, 0.0) * w
        ww = good * w
        num = np.zeros(x.shape[:-1] + (K,))
        den = np.zeros_like(num)
        for idx in np.ndindex(x.shape[:-1]):
            num[idx] = np.bincount(kc, weights=xw[idx], minlength=K)
            den[idx] = np.bincount(kc, weights=ww[idx], minlength=K)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)

    Fm, Am, Bm = meta(full), meta(A), meta(B)
    fh = np.bincount(kc, weights=w * np.nan_to_num(frac), minlength=K) / np.bincount(kc, weights=w, minlength=K)
    nwin = np.bincount(kc, weights=np.isfinite(full).all(0).astype(float), minlength=K)
    Dlt = Am - Bm                                                     # (S,4,K)
    cov = np.einsum("sik,sjk->kij", np.nan_to_num(Dlt), np.nan_to_num(Dlt)) / N_SPLIT
    cov = cov * (fh / 2.0)[:, None, None]
    np.savez_compressed(OUT / "replicate_halves.npz", keys=np.asarray(ku, dtype=str), full=Fm, A=Am, B=Bm, f_half=fh,
                        n_windows=nwin, cov_full=cov)

    # validation against Siraj estimators
    ref = an.set_index("unit_id").loc[list(ku)]
    c = np.array([1, -1, -1, 1.0])
    val = []
    good = np.isfinite(Fm).all(0)
    val.append({"quantity": "units with count-level estimates", "n": int(good.sum()), "value": float(good.mean())})
    for k, h in enumerate(HAPS):
        x, y = Fm[k][good], ref[f"fc_{h}"].to_numpy()[good]
        val.append({"quantity": f"pearson count-level l_{h} vs Siraj log2FC_meta", "n": int(good.sum()), "value": float(np.corrcoef(x, y)[0, 1])})
        val.append({"quantity": f"median (count-level l_{h} - Siraj log2FC_meta)", "n": int(good.sum()), "value": float(np.median(x - y))})
    for k, h in [(1, "10"), (2, "01"), (3, "11")]:
        x = (Fm[k] - Fm[0])[good]
        y = ref[f"skew_{h}"].to_numpy()[good]
        val.append({"quantity": f"pearson count-level d_{h} vs Siraj log2Skew_meta", "n": int(good.sum()), "value": float(np.corrcoef(x, y)[0, 1])})
    e_c = (c @ Fm)[good]
    val.append({"quantity": "pearson count-level eps vs skew eps (all units)", "n": int(good.sum()),
                "value": float(np.corrcoef(e_c, ref["eps_skew_all"].to_numpy()[good])[0, 1])})
    t2 = ref["is_t2"].to_numpy()[good]
    val.append({"quantity": "pearson count-level eps vs official eps (T2)", "n": int(t2.sum()),
                "value": float(np.corrcoef(e_c[t2], ref["epsilon_official"].to_numpy()[good][t2])[0, 1])})
    se_eps_c = np.sqrt(np.einsum("i,kij,j->k", c, cov, c))[good]
    val.append({"quantity": "median ratio SE_count(eps) / Siraj int_log2Skew_meta_SE", "n": int(good.sum()),
                "value": float(np.median(se_eps_c / ref["se_int"].to_numpy()[good]))})
    val.append({"quantity": "median ratio SE_count(l_00) / Siraj refref_log2FC_meta_SE", "n": int(good.sum()),
                "value": float(np.median(np.sqrt(cov[:, 0, 0])[good] / ref["fc_se_00"].to_numpy()[good]))})
    sd = np.sqrt(np.einsum("kii->ki", cov))[good]
    corr = cov[good] / (sd[:, :, None] * sd[:, None, :])
    for i in range(4):
        for j in range(i + 1, 4):
            val.append({"quantity": f"median noise correlation l_{HAPS[i]} vs l_{HAPS[j]} (count-level)", "n": int(good.sum()),
                        "value": float(np.nanmedian(corr[:, i, j]))})
    # half-vs-half reliability of eps
    eA, eB = np.einsum("i,sik->sk", c, Am), np.einsum("i,sik->sk", c, Bm)
    rel = np.nanmean([np.corrcoef(eA[s][good], eB[s][good])[0, 1] for s in range(N_SPLIT)])
    val.append({"quantity": "mean half-A vs half-B pearson of eps (all units)", "n": int(good.sum()), "value": float(rel)})
    v = pd.DataFrame(val)
    v.to_csv(OUT / "replicate_validation.tsv", sep="\t", index=False)
    print(v.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
