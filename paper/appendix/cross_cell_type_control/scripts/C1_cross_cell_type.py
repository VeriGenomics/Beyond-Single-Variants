#!/usr/bin/env python3
"""Cross-cell-type prediction: do cell-type-matched tracks predict Siraj MPRA better than mismatched tracks?

For every Siraj unit measured in cell type C (T1: emVar single variants; T2: the 143 non-additive pairs), the
same variant / variant pair was also scored with the tracks of every other cell type C' (Siraj tested the same
oligos in several cell lines, and each measurement was scored with its own cell type's tracks). Using those
cached predictions, we build a measured-cell x track-cell matrix of zero-shot Spearman rho. The diagonal is
the paper's cell-type mapping; the off-diagonal cells are deliberately wrong mappings.

Existing predictions only (track_family_sensitivity/results/B1_*_families_siraj.tsv.gz); no inference.
Scores: acc_his = 0.5 DNase/ATAC + 0.5 H3K (the paper's T1/T2 score, primary); acc = DNase/ATAC (secondary).
Cell types: HCT116, HepG2, K562, SK-N-SH (A549 dropped: 1 T2 pair).
ALL available units are used (no completeness filter). A prediction from track cell C' exists
only if Siraj also tested that variant / pair in C', so each matrix cell (C, C') uses the units measured in C that
have a C' prediction. The diagonal therefore uses every unit of C and equals the paper's per-cell-type value.

Specificity summaries (all on the same 1,000 locus-group bootstrap resamples, resampled globally):
  paired contrast  for each C and C' != C, on the units measured in C that have a C' prediction:
                   rho(matched) - rho(C' tracks); row contrast = mean over C'; the mean of the four row
                   contrasts is the PRIMARY summary (matched and mismatched always compared on identical units)
  unpaired         diagonal minus mean off-diagonal of the displayed matrix (what a reader computes from the
                   heatmap; mixes unit sets)
  double-centred   mean diagonal of the displayed matrix after removing row and column means
  pooled (paired)  all cell types pooled: for each cyclic shift s = 1..3, rho(matched) - rho(shifted cell's tracks)
                   on units that have the shifted prediction; mean over s
Reference matrices (no bootstrap): Spearman between predictions from different track cell types, and between
measured effects in different cell types, on the units where both exist.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

R = (_PT / "cross_cell_type_control")
ROOT = R.parent
W = _PROJECT_ROOT
TS = ROOT / "track_family_sensitivity/results"
FIG = W / "paper_outputs"
CELLS = ["HCT116", "HepG2", "K562", "SK-N-SH"]
MODELS = ["enformer", "borzoi", "alphagenome"]
LAB = {"enformer": "Enformer", "borzoi": "Borzoi", "alphagenome": "AlphaGenome"}
SCORES = ["acc_his", "acc"]
CT = {"HEPG2": "HepG2", "SKNSH": "SK-N-SH"}
N_BOOT, SEED = 1000, 20261110


def rho_fast(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = rankdata(x), rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    d = np.sqrt((rx @ rx) * (ry @ ry))
    return float(rx @ ry / d) if d > 0 else np.nan


def add_scores(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["acc_his"] = 0.5 * (d["acc"] + d["his"])
    return d


def load():
    lg_df = pd.read_csv(_PAPER / "linear_probing/splits/siraj_probe_folds.tsv", sep="\t")
    lg = dict(zip(lg_df["variant_id"], lg_df["locus_group"]))
    pf = add_scores(pd.read_csv(TS / "B1_pair_families_siraj.tsv.gz", sep="\t"))
    sf = add_scores(pd.read_csv(TS / "B1_single_families_siraj.tsv.gz", sep="\t"))
    pairs = pd.read_csv(FIG / "tables/common_sets/siraj_pairs.tsv", sep="\t")
    pairs["cell_type"] = pairs["cell_type"].replace(CT)
    pairs["pkey"] = ["|".join(sorted(t)) for t in zip(pairs["variant1"], pairs["variant2"])]
    svs = pd.read_csv(FIG / "tables/common_sets/siraj_single_variant.tsv", sep="\t")
    svs["cell_type"] = svs["cell_type"].replace(CT)
    gt = pd.read_csv(ROOT / "pair_haplotype/zero_shot/siraj/ground_truth/siraj_pair_level_table.hg38.tsv", sep="\t", low_memory=False)
    gt["cell_type"] = gt["cell_type"].replace(CT)
    gt["pkey"] = ["|".join(sorted(t)) for t in zip(gt["variant1"], gt["variant2"])]
    T1 = pd.read_csv(FIG / "tables/table1_siraj.tsv", sep="\t").set_index("metric")
    return lg, pf, sf, pairs, svs, gt, T1


def build_t2(model, pf, pairs, gt, lg, score):
    """Wide table: one row per T2 unit (pair measured in C); pred_<C'> and meas_<C'> columns."""
    t2 = pairs[pairs["is_nonadditive"] & pairs["I_exp_official"].notna()].copy()
    meas = gt[gt["mpra_epsilon"].notna()].drop_duplicates(["pkey", "cell_type"]).set_index(["pkey", "cell_type"])["mpra_epsilon"]
    t2["y"] = [meas.get((k, c), np.nan) for k, c in zip(t2["pkey"], t2["cell_type"])]
    assert len(t2) == 143 and t2["y"].notna().all()
    pm = pf[pf["model"] == model].set_index(["pair_id", "cell_type"])[score]
    pid = pairs.drop_duplicates(["pkey", "cell_type"]).set_index(["pkey", "cell_type"])["pair_id"]
    for c in CELLS:
        t2[f"pred_{c}"] = [pm.get((pid.get((k, c)), c), np.nan) if (k, c) in pid.index else np.nan for k in t2["pkey"]]
        t2[f"meas_{c}"] = [meas.get((k, c), np.nan) for k in t2["pkey"]]
    t2["matched_pred"] = [pm.get((p, c), np.nan) for p, c in zip(t2["pair_id"], t2["cell_type"])]
    t2["group"] = t2["variant1"].map(lg).fillna(t2["pkey"])
    return t2.rename(columns={"cell_type": "meas_cell"})


def build_t1(model, sf, svs, lg, score):
    s = svs[svs["is_sig"]].copy()
    sm = sf[sf["model"] == model].set_index(["variant_key", "cell_type"])[score]
    allmeas = svs.drop_duplicates(["variant_key", "cell_type"]).set_index(["variant_key", "cell_type"])["experimental_effect"]
    s["y"] = s["experimental_effect"]
    s["matched_pred"] = [sm.get((v, c), np.nan) for v, c in zip(s["variant_key"], s["cell_type"])]
    for c in CELLS:
        s[f"pred_{c}"] = sm.reindex(pd.MultiIndex.from_arrays([s["variant_key"], np.repeat(c, len(s))])).to_numpy()
        s[f"meas_{c}"] = allmeas.reindex(pd.MultiIndex.from_arrays([s["variant_key"], np.repeat(c, len(s))])).to_numpy()
    s["group"] = s["variant_key"].map(lg).fillna(s["variant_key"])
    return s.rename(columns={"cell_type": "meas_cell"})


def analyse(task, model, score, u, rng, rows_m, rows_s, rows_ref):
    u = u[u["meas_cell"].isin(CELLS)].dropna(subset=["y", "matched_pred"]).reset_index(drop=True)
    codes, _ = pd.factorize(u["group"])
    G = codes.max() + 1
    k = len(CELLS)
    cell = np.array([CELLS.index(c) for c in u["meas_cell"]])
    y = u["y"].to_numpy(float)
    P = u[[f"pred_{c}" for c in CELLS]].to_numpy(float)
    avail = ~np.isnan(P)
    n_cell = np.bincount(cell, minlength=k)

    def stats(idx):
        ci_, av = cell[idx], avail[idx]
        M = np.full((k, k), np.nan)
        PD = np.full((k, k), np.nan)  # paired: matched - mismatched on the same units
        for i in range(k):
            for j in range(k):
                sel = idx[(ci_ == i) & av[:, j]]
                if len(sel) < 5:
                    continue
                M[i, j] = rho_fast(P[sel, j], y[sel])
                if j != i:
                    PD[i, j] = rho_fast(P[sel, i], y[sel]) - M[i, j]
        row = np.nanmean(PD, axis=1)
        unp = np.array([M[i, i] - np.nanmean(np.delete(M[i], i)) for i in range(k)])
        D = M - np.nanmean(M, 1, keepdims=True) - np.nanmean(M, 0, keepdims=True) + np.nanmean(M)
        pm_all = rho_fast(P[idx, ci_], y[idx])
        pdiff, pmis = [], []
        for sh in range(1, k):
            jj = (ci_ + sh) % k
            ok = av[np.arange(len(idx)), jj]
            sel = idx[ok]
            r_mis = rho_fast(P[sel, jj[ok]], y[sel])
            pmis.append(r_mis)
            pdiff.append(rho_fast(P[sel, ci_[ok]], y[sel]) - r_mis)
        return M, row, float(np.mean(row)), float(np.mean(unp)), float(np.nanmean(np.diag(D))), pm_all, float(np.mean(pmis)), float(np.mean(pdiff))

    base = np.arange(len(u))
    M0, row0, mrow0, unp0, dc0, pm0, pmis0, pd0 = stats(base)
    B = {"M": [], "row": [], "mrow": [], "unp": [], "dc": [], "pd": []}
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[codes]
        M, row, mrow, unp, dc, pm, pmis, pdv = stats(np.repeat(base, w))
        for key, v in zip(["M", "row", "mrow", "unp", "dc", "pd"], [M, row, mrow, unp, dc, pdv]):
            B[key].append(v)
    BM, Brow = np.array(B["M"]), np.array(B["row"])
    ci = lambda a: (float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5)))
    for i, c in enumerate(CELLS):
        for j, c2 in enumerate(CELLS):
            lo, hi = ci(BM[:, i, j])
            rows_m.append({"task": task, "model": LAB[model], "score": score, "measured_cell": c, "track_cell": c2,
                           "matched": c == c2, "rho": M0[i, j], "ci_lo": lo, "ci_hi": hi,
                           "n_units": int(((cell == i) & avail[:, j]).sum()), "n_units_measured_cell": int(n_cell[i])})
        lo, hi = ci(Brow[:, i])
        rows_s.append({"task": task, "model": LAB[model], "score": score, "summary": f"row contrast (paired): {c}",
                       "matched": M0[i, i], "mismatched_mean": float(np.nanmean(np.delete(M0[i], i))),
                       "difference": row0[i], "ci_lo": lo, "ci_hi": hi, "frac_boot_gt0": float(np.mean(Brow[:, i] > 0)),
                       "diag_is_row_max": bool(np.nanargmax(M0[i]) == i), "n_units": int(n_cell[i])})
    offd = M0[~np.eye(k, dtype=bool)]
    for name, v0, Bv, mt, mm in [
            ("mean row contrast, paired (primary)", mrow0, B["mrow"], np.nanmean(np.diag(M0)), np.nanmean(offd)),
            ("mean row contrast, unpaired (heatmap)", unp0, B["unp"], np.nanmean(np.diag(M0)), np.nanmean(offd)),
            ("double-centred mean diagonal", dc0, B["dc"], np.nan, np.nan),
            ("pooled matched - mean cyclic mismatched (paired)", pd0, B["pd"], pm0, pmis0)]:
        lo, hi = ci(Bv)
        rows_s.append({"task": task, "model": LAB[model], "score": score, "summary": name, "matched": mt, "mismatched_mean": mm,
                       "difference": v0, "ci_lo": lo, "ci_hi": hi, "frac_boot_gt0": float(np.mean(np.asarray(Bv) > 0)),
                       "diag_is_row_max": int(sum(np.nanargmax(M0[i]) == i for i in range(k))), "n_units": len(u)})
    for i, c in enumerate(CELLS):
        ii = np.flatnonzero(cell == i)
        for j, c2 in enumerate(CELLS):
            pp = pd.DataFrame({"a": P[ii, i], "b": P[ii, j]}).dropna()
            pr = spearmanr(pp["a"], pp["b"])[0] if len(pp) >= 10 else np.nan
            mv = u.loc[ii, [f"meas_{c}", f"meas_{c2}"]].dropna()
            ms = spearmanr(mv.iloc[:, 0], mv.iloc[:, 1])[0] if len(mv) >= 10 and c != c2 else (1.0 if c == c2 else np.nan)
            rows_ref.append({"task": task, "model": LAB[model], "score": score, "measured_cell": c, "other_cell": c2,
                             "pred_vs_pred_rho": pr, "n_pred_pairs": len(pp), "meas_vs_meas_rho": ms, "n_meas_pairs": len(mv),
                             "n_units": len(ii)})
    print(f"{task:16s} {LAB[model]:11s} {score:7s} n={len(u):6d} diag={np.round(np.diag(M0), 3)} "
          f"paired={mrow0:+.3f} [{ci(B['mrow'])[0]:+.3f}, {ci(B['mrow'])[1]:+.3f}] unpaired={unp0:+.3f} "
          f"pooled paired={pd0:+.3f} [{ci(B['pd'])[0]:+.3f}, {ci(B['pd'])[1]:+.3f}]", flush=True)


def main():
    for d in ["results", "figures"]:
        (R / d).mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    lg, pf, sf, pairs, svs, gt, T1 = load()
    rows_m, rows_s, rows_ref, checks = [], [], [], []
    for model in MODELS:
        for score in SCORES:
            t2 = build_t2(model, pf, pairs, gt, lg, score)
            t1 = build_t1(model, sf, svs, lg, score)
            if score == "acc_his":
                # reproduce Table 1 with the paper's matched mapping on the full canonical sets
                for name, got, ref in [
                    (f"T2 rho {model}", spearmanr(t2["matched_pred"], t2["y"])[0], T1.loc["T2 interaction rho", f"zero_shot:{model}"]),
                    (f"T1 emVar rho {model}", spearmanr(t1["matched_pred"], t1["y"], nan_policy="omit")[0],
                     T1.loc["T1 rho, emVar subset", f"zero_shot:{model}"])]:
                    ok = bool(np.isclose(got, ref, atol=1e-9))
                    checks.append({"check": name, "got": got, "reference": ref, "match": ok})
                    print(("REPRODUCED " if ok else "MISMATCH ") + f"{name}: {got:.4f} vs {ref:.4f}", flush=True)
            for task, u in [("T2 (143 pairs)", t2), ("T1 emVar", t1)]:
                # sanity: pred_<own cell> equals the matched prediction
                own = np.array([u.loc[i, f"pred_{c}"] if c in CELLS else np.nan for i, c in zip(u.index, u["meas_cell"])])
                ok = np.allclose(own[~np.isnan(own)], u["matched_pred"].to_numpy()[~np.isnan(own)])
                assert ok, f"{task} {model} {score}: own-cell lookup differs from matched prediction"
                analyse(task, model, score, u, rng, rows_m, rows_s, rows_ref)
    pd.DataFrame(rows_m).to_csv(R / "results/C1_cross_cell_matrix.tsv", sep="\t", index=False)
    pd.DataFrame(rows_s).to_csv(R / "results/C1_specificity_summary.tsv", sep="\t", index=False)
    pd.DataFrame(rows_ref).to_csv(R / "results/C1_reference_similarity.tsv", sep="\t", index=False)
    pd.DataFrame(checks).to_csv(R / "results/C1_reproduction_checks.tsv", sep="\t", index=False)
    print(f"reproduction: {sum(c['match'] for c in checks)}/{len(checks)}")


if __name__ == "__main__":
    main()
