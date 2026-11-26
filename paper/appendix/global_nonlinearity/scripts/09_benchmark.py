#!/usr/bin/env python3
"""Stage 4: T2 / T3 with corrected interaction targets, reusing the paper's evaluation code unchanged.

T2: rows come from 22_combined_pairwise_scatter.build_rows() (row3 = zero-shot, row4 = linear probe), exactly as 32_table1.py.
    The measured target column is swapped for: original official eps (reproduces Table 1, asserted), cross-fitted reporter-scale
    residual eps, cross-fitted latent eps -- for each (table, scope, link) available. Representations are never mixed: the
    log2fc table is scored against its own raw eps and its own residuals. Distance baselines: 1/distance (zero-shot) and the
    OOF distance fit (probe) refitted on each target. 95% CIs and paired differences: bootstrap over frozen locus groups (2,000).
T3: 23_combined_epistasis_pr.load_all_curves() with the Siraj row labels swapped (official -> matched raw rule -> corrected
    residual rule, from 07_significance.py); Abell labels untouched. Pair-level aggregation, candidate universe and scores are the
    paper's. CIs on AUROC / AP: stratified pair-level bootstrap (500; positives and negatives resampled separately).
Outputs: results/benchmark/{t2_long,t2_summary,t3_summary}.tsv
"""
from __future__ import annotations

import glob
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from lib_io import RES, SEED, load_mod, p

OUT = RES / "benchmark"
OUT.mkdir(parents=True, exist_ok=True)
FS = p("figure_scripts")
sys.path.insert(0, str(FS))
m22 = load_mod("m22", FS / "22_combined_pairwise_scatter.py")
m23 = load_mod("m23", FS / "23_combined_epistasis_pr.py")
MODELS = list(m22.MODEL_ORDER)
B = 2000


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def boot_rho(df, cols_y, col_s, groups, rng):
    """paired bootstrap of Spearman(target, score) for several targets on the same resamples."""
    g = df[groups].to_numpy()
    ug, inv = np.unique(g, return_inverse=True)
    idx_by = [np.flatnonzero(inv == i) for i in range(len(ug))]
    out = {c: np.empty(B) for c in cols_y}
    for b in range(B):
        pick = rng.integers(0, len(ug), len(ug))
        ii = np.concatenate([idx_by[j] for j in pick])
        for c in cols_y:
            out[c][b] = spearman(df[c].to_numpy()[ii], df[col_s].to_numpy()[ii])
    return out


def targets():
    """unit-level corrected targets per (table, scope, link) from the CV out-of-fold file (GLS weighting)."""
    oof = pd.read_csv(RES / "cv_eval" / "oof_units.tsv.gz", sep="\t", low_memory=False)
    oof = oof[(oof["weighting"] == "gls") & oof["table"].str.startswith("siraj")]
    st = []
    for t in ["siraj_anchored", "siraj_log2fc"]:
        d = pd.read_csv(RES / "stage1" / f"{t}.tsv.gz", sep="\t", low_memory=False)[["unit_id", "variant1", "variant2"]]
        o = oof[oof["table"] == t].merge(d, on="unit_id", how="left")
        st.append(o)
    return pd.concat(st, ignore_index=True)


def t2():
    rng = np.random.default_rng(SEED)
    _, _, _, row3, row4 = m22.build_rows()
    # build_rows() drops cell_type; its rows follow zero_shot_pair_scores("siraj") order after the same filter (positional)
    zs_s = m22.zero_shot_pair_scores("siraj")
    zs_s = zs_s[zs_s["is_nonadditive"] & zs_s["I_exp_official"].notna()].reset_index(drop=True)
    folds = m22.load_variant_folds("siraj")
    T1 = pd.read_csv(p("table1"), sep="\t").set_index("metric")
    tg = targets()
    lg = pd.read_csv(p("probe_folds_siraj"), sep="\t").set_index("variant_id")["locus_group"]
    combos = tg[["table", "scope", "link"]].drop_duplicates().itertuples(index=False)
    rows, longs = [], []
    canon = {"HEPG2": "HepG2", "SKNSH": "SK-N-SH"}
    for table, scope, link in combos:
        sub = tg[(tg["table"] == table) & (tg["scope"] == scope) & (tg["link"] == link)]
        key = sub.set_index(["variant1", "variant2", "cell_type"])
        for readout, R, ycol, scol in [("zero_shot", row3, "I_exp_fallback", "prediction"), ("linear_probe", row4, "epsilon_exp", "epsilon_pred")]:
            for model in MODELS + ["distance"]:
                base = R[MODELS[0] if model == "distance" else model].copy().reset_index(drop=True)
                assert len(base) == len(zs_s) and (base["variant1"].to_numpy() == zs_s["variant1"].to_numpy()).all() \
                    and (base["variant2"].to_numpy() == zs_s["variant2"].to_numpy()).all()
                base["cell_type"] = zs_s["cell_type"].replace(canon).to_numpy()
                k = list(zip(base["variant1"], base["variant2"], base["cell_type"]))
                missing = [x for x in k if x not in key.index]
                assert not missing, f"{table} {readout} {model}: {len(missing)} T2 rows without CV targets"
                base["t_orig"] = base[ycol].to_numpy()
                base["t_raw"] = key.loc[k, "eps_raw"].to_numpy()
                base["t_residual"] = key.loc[k, "eps_residual"].to_numpy()
                base["t_latent"] = key.loc[k, "eps_latent"].to_numpy()
                base["t_residual_prof"] = key.loc[k, "eps_residual_prof"].to_numpy()
                if table == "siraj_anchored":
                    dev = np.abs(base["t_raw"] - base["t_orig"]).max()
                    assert dev < 1e-9, f"anchored raw eps != paper target ({dev})"
                if model == "distance":
                    if readout == "zero_shot":
                        s = m22.distance_score(base["variant1"], base["variant2"])
                        for c in ["t_orig", "t_raw", "t_residual", "t_residual_prof", "t_latent"]:
                            base[f"s_{c}"] = s
                    else:
                        for c in ["t_orig", "t_raw", "t_residual", "t_residual_prof", "t_latent"]:
                            base[f"s_{c}"] = m22.distance_oof_prediction(base, c, folds)
                else:
                    for c in ["t_orig", "t_raw", "t_residual", "t_residual_prof", "t_latent"]:
                        base[f"s_{c}"] = base[scol].to_numpy()
                ref = T1.loc["T2 interaction rho", f"{readout}:{model}"]
                rho_orig = spearman(base["t_orig"], base["s_t_orig"])
                assert abs(rho_orig - ref) < 1e-6, f"T2 {readout} {model} does not reproduce Table 1 ({rho_orig} vs {ref})"
                base["locus_group"] = base["variant1"].map(lg)
                assert base["locus_group"].notna().all()
                bs = {}
                for c in ["t_raw", "t_residual", "t_residual_prof", "t_latent"]:
                    tmp = base[[c, f"s_{c}", "locus_group"]].rename(columns={c: "y", f"s_{c}": "s"})
                    bs[c] = boot_rho(tmp.assign(y2=tmp["y"]), ["y"], "s", "locus_group", np.random.default_rng(SEED))["y"]
                r = {"table": table, "scope": scope, "link": link, "readout": readout, "model": model, "n": len(base),
                     "rho_table1": ref}
                for c in ["t_raw", "t_residual", "t_residual_prof", "t_latent"]:
                    r[f"rho_{c[2:]}"] = spearman(base[c], base[f"s_{c}"])
                    r[f"rho_{c[2:]}_lo"], r[f"rho_{c[2:]}_hi"] = np.percentile(bs[c], [2.5, 97.5])
                for c in ["t_residual", "t_residual_prof", "t_latent"]:
                    dlt = bs[c] - bs["t_raw"]
                    r[f"diff_{c[2:]}_minus_raw"] = r[f"rho_{c[2:]}"] - r["rho_raw"]
                    r[f"diff_{c[2:]}_lo"], r[f"diff_{c[2:]}_hi"] = np.percentile(dlt, [2.5, 97.5])
                r["sign_agree_raw_residual"] = float((np.sign(base["t_raw"]) == np.sign(base["t_residual"])).mean())
                r["spearman_raw_vs_residual_target"] = spearman(base["t_raw"], base["t_residual"])
                rows.append(r)
                longs.append(base.assign(table=table, scope=scope, link=link, readout=readout, model=model)[
                    ["table", "scope", "link", "readout", "model", "variant1", "variant2", "cell_type", "locus_group",
                     "t_orig", "t_raw", "t_residual", "t_residual_prof", "t_latent", "s_t_orig", "s_t_residual"]])
            print(f"T2 {table} {scope} {link} {readout} done", flush=True)
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "t2_summary.tsv", sep="\t", index=False)
    pd.concat(longs).to_csv(OUT / "t2_long.tsv.gz", sep="\t", index=False)
    print(s[["table", "scope", "link", "readout", "model", "rho_raw", "rho_residual", "rho_residual_prof", "diff_residual_prof_lo", "diff_residual_prof_hi", "rho_latent"]]
          .round(3).to_string(index=False))


def t3():
    files = sorted(glob.glob(str(RES / "significance" / "labels_siraj_*.tsv.gz")))
    orig_load = m23.load_zeroshot_all_models
    orig_curve = m23.compute_curve
    lg = pd.read_csv(p("probe_folds_siraj"), sep="\t").set_index("variant_id")["locus_group"]
    canon = {"HEPG2": "HepG2", "SKNSH": "SK-N-SH"}
    captured = []

    def curve_capture(y, s, already_subsampled=False):
        res = orig_curve(y, s, already_subsampled)
        captured.append((np.asarray(y, bool), np.asarray(s, float)))
        return res

    m23.compute_curve = curve_capture
    T1 = pd.read_csv(p("table1"), sep="\t").set_index("metric")
    variants = [("official", None, None)]
    for f in files:
        lab = pd.read_csv(f, sep="\t", low_memory=False)
        tag = f.split("labels_")[1].replace(".tsv.gz", "")
        variants += [(f"{tag}:matched_raw", lab, "pos_raw"), (f"{tag}:residual", lab, "pos_residual")]
        if "pos_residual_prof" in lab:
            variants += [(f"{tag}:residual_prof", lab, "pos_residual_prof")]
    rows = []
    for name, lab, col in variants:
        if lab is None:
            m23.load_zeroshot_all_models = orig_load
        else:
            mp = {(a, b, c): bool(v) for a, b, c, v in zip(lab["variant1"], lab["variant2"], lab["cell_type"], lab[col])}

            def patched(dataset, mp=mp):
                df = orig_load(dataset)
                if dataset == "siraj":
                    keys = zip(df["variant1"], df["variant2"], df["cell_type"].replace(canon))
                    df = df.copy()
                    df["label_epistatic"] = [mp.get(k, False) for k in keys]
                return df
            m23.load_zeroshot_all_models = patched
        captured.clear()
        curves = m23.load_all_curves()
        # captured order follows load_all_curves: per dataset, per readout: models..., distance, zero
        i = 0
        for (dataset, readout), per_model in curves.items():
            for model in list(per_model.keys()):
                y, s = captured[i]
                i += 1
                if dataset != "siraj" or model == m23.ZERO_KEY:
                    continue
                r = {"labels": name, "readout": readout, "model": model, "n_pairs": len(y), "n_pos": int(y.sum()),
                     "prevalence": float(y.mean()), "auroc": per_model[model]["auroc"], "ap": per_model[model]["ap"]}
                if name == "official":
                    mk = "distance" if model == m23.DISTANCE_KEY else model
                    for met, lab_ in [("auroc", "T3 AUROC"), ("ap", "T3 AP")]:
                        ref = T1.loc[lab_, f"{readout}:{mk}"]
                        assert abs(r[met] - ref) < 1e-6, f"T3 {readout} {model} {met} not reproduced ({r[met]} vs {ref})"
                rows.append(r | {"_y": y, "_s": s})
        assert i == len(captured)
    m23.load_zeroshot_all_models, m23.compute_curve = orig_load, orig_curve
    # locus bootstrap: pair order is the canonical eval_keys order (pos keys then neg keys); recover groups via zero-shot table
    zs = orig_load("siraj")
    zs["pkey"] = [m23.pkey(a, b) for a, b in zip(zs["variant1"], zs["variant2"])]
    out = []
    rng = np.random.default_rng(SEED)
    for r in rows:
        y, s = r.pop("_y"), r.pop("_s")
        if y.sum() < 2:
            r["auroc_lo"] = r["auroc_hi"] = r["ap_lo"] = r["ap_hi"] = np.nan
            out.append(r)
            continue
        au, ap = [], []
        n = len(y)
        for _ in range(500):     # pair-level bootstrap (labels are pair-level); stratified to keep positives
            ii = np.concatenate([rng.choice(np.flatnonzero(y), y.sum()), rng.choice(np.flatnonzero(~y), (~y).sum())])
            au.append(roc_auc_score(y[ii], s[ii]))
            ap.append(average_precision_score(y[ii], s[ii]))
        r["auroc_lo"], r["auroc_hi"] = np.percentile(au, [2.5, 97.5])
        r["ap_lo"], r["ap_hi"] = np.percentile(ap, [2.5, 97.5])
        out.append(r)
    t = pd.DataFrame(out)
    t.to_csv(OUT / "t3_summary.tsv", sep="\t", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("t2", "both"):
        t2()
    if which in ("t3", "both"):
        t3()
