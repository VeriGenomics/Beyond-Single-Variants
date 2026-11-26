#!/usr/bin/env python3
"""Step 7 of the global-nonlinearity protocol: rescore all models on eps_clean, using the paper's own evaluation code.

The protocol's rescore() is replaced by the paper's populations and scoring, so that the original numbers equal Table 1:
  T2: 22_combined_pairwise_scatter.build_rows() rows (Siraj: 143 official non-additive units; Abell: all 1,673 set pairs),
      zero-shot score = I_<model>, probe score = epsilon_pred, distance baselines as in the paper (1/distance; OOF distance fit
      refitted on each target). Spearman(score, eps) vs Spearman(score, eps_clean); 95% CIs and the paired difference from a
      locus bootstrap (2,000 resamples, same resamples for both targets). Siraj eps-based rho is asserted equal to Table 1.
  T3: 23_combined_epistasis_pr.load_all_curves() (pair-level aggregation, canonical candidate pool, |score|) with the row
      labels swapped: official (asserted = Table 1 for Siraj) -> the protocol's BH rule on raw eps (matched rule) -> T3_clean.
      CIs: stratified pair-level bootstrap (500), as in 09_benchmark.py.
Inputs: results/units_{dataset}_{variant}.tsv.gz from run_steps.py. Output: results/{t2,t3}_rescore_{variant}.tsv
Usage: rescore.py --variant {protocol,exactcov}
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
# Working directory for outputs: $PREDICTION_TABLES/global_nonlinearity/protocol_v2 (code stays in the repo).
WORK = Path(__import__("os").environ.get("PREDICTION_TABLES", str(Path(__import__("os").environ.get("PROJECT_ROOT", ".")) / "prediction_tables"))) / "global_nonlinearity" / "protocol_v2"
(WORK / "results").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
SCRIPTS = HERE.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import epistasis_correction as ec  # noqa: E402
from lib_io import SEED, load_mod, p  # noqa: E402

FS = p("figure_scripts")
sys.path.insert(0, str(FS))
m22 = load_mod("m22", FS / "22_combined_pairwise_scatter.py")
m23 = load_mod("m23", FS / "23_combined_epistasis_pr.py")
MODELS = list(m22.MODEL_ORDER)
OUT = WORK / "results"
CANON = {"HEPG2": "HepG2", "SKNSH": "SK-N-SH"}
B = 2000


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def units(dataset, variant):
    u = pd.read_csv(OUT / f"units_{dataset}_{variant}.tsv.gz", sep="\t", low_memory=False)
    u["T3_rawrule"] = ec.bh(2 * norm.sf(np.abs(u["eps"] / u["eps_se"]))).astype(int)
    return u


def t2(variant):
    rng_seed = SEED
    row1, row2, _, row3, row4 = m22.build_rows()
    T1 = pd.read_csv(p("table1"), sep="\t").set_index("metric")
    rows = []
    for dataset, zs_rows, lp_rows in [("siraj", row3, row4), ("abell", row1, row2)]:
        u = units(dataset, variant)
        if dataset == "siraj":
            zs = m22.zero_shot_pair_scores("siraj")
            zs = zs[zs["is_nonadditive"] & zs["I_exp_official"].notna()].reset_index(drop=True)
            cts = zs["cell_type"].replace(CANON).to_numpy()
            key = u.set_index(["variant1", "variant2", "cell_type"])
        else:
            key = u.set_index(["variant1", "variant2"])
        folds = m22.load_variant_folds(dataset)
        for readout, R, ycol, scol in [("zero_shot", zs_rows, "I_exp_fallback", "prediction"), ("linear_probe", lp_rows, "epsilon_exp", "epsilon_pred")]:
            for model in MODELS + ["distance"]:
                base = R[MODELS[0] if model == "distance" else model].copy().reset_index(drop=True)
                if dataset == "siraj":
                    assert len(base) == len(zs) and (base["variant1"].to_numpy() == zs["variant1"].to_numpy()).all()
                    k = list(zip(base["variant1"], base["variant2"], cts))
                else:
                    k = list(zip(base["variant1"], base["variant2"]))
                sub = key.loc[k]
                base["eps"] = sub["eps"].to_numpy()
                base["eps_clean"] = sub["eps_clean"].to_numpy()
                base["locus"] = sub["locus_id"].to_numpy()
                dev = np.abs(base["eps"] - base[ycol]).max()
                assert dev < 1e-9, f"{dataset} {readout} {model}: eps != paper target ({dev})"
                for c in ["eps", "eps_clean"]:
                    if model == "distance":
                        base[f"s_{c}"] = (m22.distance_score(base["variant1"], base["variant2"]) if readout == "zero_shot"
                                          else m22.distance_oof_prediction(base, c, folds))
                    else:
                        base[f"s_{c}"] = base[scol].to_numpy()
                r_orig = spearman(base["eps"], base["s_eps"])
                if dataset == "siraj":
                    ref = T1.loc["T2 interaction rho", f"{readout}:{model}"]
                    assert abs(r_orig - ref) < 1e-6, f"T2 {readout} {model}: {r_orig} vs Table 1 {ref}"
                ug, inv = np.unique(base["locus"].to_numpy(), return_inverse=True)
                idx_by = [np.flatnonzero(inv == i) for i in range(len(ug))]
                rng = np.random.default_rng(rng_seed)
                bo, bc = np.empty(B), np.empty(B)
                for b in range(B):
                    ii = np.concatenate([idx_by[j] for j in rng.integers(0, len(ug), len(ug))])
                    bo[b] = spearman(base["eps"].to_numpy()[ii], base["s_eps"].to_numpy()[ii])
                    bc[b] = spearman(base["eps_clean"].to_numpy()[ii], base["s_eps_clean"].to_numpy()[ii])
                r_clean = spearman(base["eps_clean"], base["s_eps_clean"])
                rows.append({"dataset": dataset, "readout": readout, "model": model, "n": len(base), "n_loci": len(ug),
                             "rho_orig": r_orig, "rho_orig_lo": np.nanpercentile(bo, 2.5), "rho_orig_hi": np.nanpercentile(bo, 97.5),
                             "rho_clean": r_clean, "rho_clean_lo": np.nanpercentile(bc, 2.5), "rho_clean_hi": np.nanpercentile(bc, 97.5),
                             "diff": r_clean - r_orig, "diff_lo": np.nanpercentile(bc - bo, 2.5), "diff_hi": np.nanpercentile(bc - bo, 97.5),
                             "spearman_eps_vs_clean": spearman(base["eps"], base["eps_clean"])})
            print(f"T2 {dataset} {readout} done", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"t2_rescore_{variant}.tsv", sep="\t", index=False)
    print(t.round(3).to_string(index=False))


def t3(variant):
    lab = {ds: units(ds, variant) for ds in ["siraj", "abell"]}
    orig_load, orig_curve = m23.load_zeroshot_all_models, m23.compute_curve
    captured = []

    def curve_capture(y, s, already_subsampled=False):
        captured.append((np.asarray(y, bool), np.asarray(s, float)))
        return orig_curve(y, s, already_subsampled)

    m23.compute_curve = curve_capture
    T1 = pd.read_csv(p("table1"), sep="\t").set_index("metric")
    rows = []
    for name, col in [("official", None), ("protocol BH rule on raw eps", "T3_rawrule"), ("protocol BH rule on eps_clean (T3_clean)", "T3_clean")]:
        if col is None:
            m23.load_zeroshot_all_models = orig_load
        else:
            mp_s = {(a, b, c): bool(v) for a, b, c, v in zip(lab["siraj"]["variant1"], lab["siraj"]["variant2"], lab["siraj"]["cell_type"], lab["siraj"][col])}
            mp_a = {(a, b): bool(v) for a, b, v in zip(lab["abell"]["variant1"], lab["abell"]["variant2"], lab["abell"][col])}

            def patched(dataset, mp_s=mp_s, mp_a=mp_a):
                df = orig_load(dataset).copy()
                if dataset == "siraj":
                    df["label_epistatic"] = [mp_s.get(k, False) for k in zip(df["variant1"], df["variant2"], df["cell_type"].replace(CANON))]
                else:
                    df["label_epistatic"] = [mp_a.get(k, mp_a.get((k[1], k[0]), False)) for k in zip(df["variant1"], df["variant2"])]
                return df
            m23.load_zeroshot_all_models = patched
        captured.clear()
        curves = m23.load_all_curves()
        i = 0
        for (dataset, readout), per_model in curves.items():
            for model in list(per_model.keys()):
                y, s = captured[i]
                i += 1
                if model == m23.ZERO_KEY:
                    continue
                mk = "distance" if model == m23.DISTANCE_KEY else model
                r = {"labels": name, "dataset": dataset, "readout": readout, "model": mk, "n_pairs": len(y), "n_pos": int(y.sum()),
                     "auroc": per_model[model]["auroc"], "ap": per_model[model]["ap"], "_y": y, "_s": s}
                if name == "official" and dataset == "siraj":
                    for met, lab_ in [("auroc", "T3 AUROC"), ("ap", "T3 AP")]:
                        ref = T1.loc[lab_, f"{readout}:{mk}"]
                        assert abs(r[met] - ref) < 1e-6, f"T3 {readout} {mk} {met}: {r[met]} vs Table 1 {ref}"
                rows.append(r)
        assert i == len(captured)
    m23.load_zeroshot_all_models, m23.compute_curve = orig_load, orig_curve
    rng = np.random.default_rng(SEED)
    for r in rows:
        y, s = r.pop("_y"), r.pop("_s")
        if y.sum() < 2:
            r["auroc_lo"] = r["auroc_hi"] = r["ap_lo"] = r["ap_hi"] = np.nan
            continue
        au, ap = [], []
        for _ in range(500):
            ii = np.concatenate([rng.choice(np.flatnonzero(y), y.sum()), rng.choice(np.flatnonzero(~y), (~y).sum())])
            au.append(roc_auc_score(y[ii], s[ii]))
            ap.append(average_precision_score(y[ii], s[ii]))
        r["auroc_lo"], r["auroc_hi"] = np.percentile(au, [2.5, 97.5])
        r["ap_lo"], r["ap_hi"] = np.percentile(ap, [2.5, 97.5])
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"t3_rescore_{variant}.tsv", sep="\t", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["protocol", "exactcov"])
    a = ap.parse_args()
    t2(a.variant)
    t3(a.variant)
