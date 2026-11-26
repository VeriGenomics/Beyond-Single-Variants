#!/usr/bin/env python3
"""Stage 1: harmonised four-haplotype tables + estimator audit.

Siraj unit = variant pair x cell type in the benchmark pair table (siraj_pair_level_table.hg38.tsv) with all four activities.
Two activity representations (kept separate everywhere downstream):
  anchored : y00 = r = refref_log2FC_meta ; y_h = r + h_log2Skew_meta     (official eps reproduced exactly; PRIMARY)
  log2fc   : y_h = h_log2FC_meta                                           (pure absolute estimator; SENSITIVITY)
Abell (secondary, GM12878): anchored on Abell's DESeq2 'Expression' term: y00 = expr, y_h = expr + Allele_h.

Measurement covariance (per unit, 4x4, order 00,10,01,11):
  anchored : Var(r) J + Sigma_d, Sigma_d from a shared-REF model for the skews: Var(d_h) = v_h + v0, Cov(d_h, d_h') = v0,
             v0 = (sum_h Var(d_h) - Var(int)) / 2 (identified from Siraj's int_log2Skew_meta_SE), clipped to [0, min Var(d_h)].
             r is assumed independent of the skews (limitation; checked against count-level replicate halves in 02).
  log2fc   : diag(SE_h^2) (separate oligos; cross-haplotype covariance checked in 02).
Outputs: results/stage1/{siraj_anchored,siraj_log2fc,abell_anchored,abell_anchored_sumcoded}.tsv.gz, stage1_checks.tsv,
         tables/tableA_data_qc.tsv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lib_io import (CFG, CT_CANON, HAPS, RES, SEED, SIRAJ_HAP_COL, TAB, assign_folds, hg19_key, locus_components, p)

OUT = RES / "stage1"
OUT.mkdir(parents=True, exist_ok=True)
checks = []


def chk(name, value, ok=True):
    checks.append({"check": name, "value": value, "pass": bool(ok)})
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {value}", flush=True)


def shared_ref_cov(var_d: np.ndarray, var_int: np.ndarray, var_r: np.ndarray):
    """var_d: (n,3) variances of d10,d01,d11; returns (n,4,4) covariance of (y00,y10,y01,y11)=(r, r+d10, r+d01, r+d11)."""
    v0 = (var_d.sum(1) - var_int) / 2.0
    v0_raw = v0.copy()
    v0 = np.clip(v0, 0, var_d.min(1))
    n = len(var_r)
    S = np.zeros((n, 4, 4))
    S += var_r[:, None, None]
    Sd = np.zeros((n, 4, 4))
    for i in range(1, 4):
        for j in range(1, 4):
            Sd[:, i, j] = var_d[:, i - 1] if i == j else v0
    return S + Sd, v0_raw


def cov_cols(S: np.ndarray) -> dict:
    out = {}
    for i, a in enumerate(HAPS):
        for j, b in enumerate(HAPS):
            if j >= i:
                out[f"cov_{a}_{b}"] = S[:, i, j]
    return out


def build_siraj():
    pt = pd.read_csv(p("siraj_pair_table"), sep="\t", low_memory=False)
    chk("siraj pair table rows", len(pt), len(pt) == 9988)
    pt["cell_type"] = pt["cell_type"].map(CT_CANON)
    pt["key"] = hg19_key(pt["variant1_hg19"]) + "|" + hg19_key(pt["variant2_hg19"]) + "|" + pt["cell_type"]
    mw = pd.read_csv(p("siraj_meta_windows"), sep="\t")
    mw["cell_type"] = mw["cell_type"].map(CT_CANON)
    mw["key"] = hg19_key(mw["v1"]) + "|" + hg19_key(mw["v2"]) + "|" + mw["cell_type"]
    chk("meta_windows unique keys", int(mw["key"].duplicated().sum()), mw["key"].duplicated().sum() == 0)
    d = pt.merge(mw.drop(columns=["v1", "v2", "cell_type", "distance"]), on="key", how="left", validate="one_to_one")
    acts = [f"activity_{SIRAJ_HAP_COL[h]}" for h in HAPS]
    has = d[acts].notna().all(1)
    chk("pair-table rows with all 4 activities", int(has.sum()), has.sum() == 9978)
    chk("rows with activities but no meta_windows match", int((has & d["refref_log2FC_meta"].isna()).sum()),
        (has & d["refref_log2FC_meta"].isna()).sum() == 0)
    # haplotype -> column mapping: pair-table activity_* must equal Siraj log2FC_meta of the same haplotype label
    for h in HAPS:
        dev = float((d.loc[has, f"activity_{SIRAJ_HAP_COL[h]}"] - d.loc[has, f"{SIRAJ_HAP_COL[h]}_log2FC_meta"]).abs().max())
        chk(f"activity_{SIRAJ_HAP_COL[h]} == {SIRAJ_HAP_COL[h]}_log2FC_meta (max |diff|)", dev, dev < 1e-9)
    d = d[has].reset_index(drop=True)

    # official epsilon (ref/alt, sign-fixed) reproduction
    eps_recon = d["altalt_log2Skew_meta"] - d["altref_log2Skew_meta"] - d["refalt_log2Skew_meta"]
    off = d["mpra_epsilon"].notna()
    dev = float((eps_recon[off] - d.loc[off, "mpra_epsilon"]).abs().max())
    chk("official eps (mpra_epsilon, ref/alt) == aa-ar-ra of log2Skew_meta on all official rows (n, max|diff|)",
        f"{int(off.sum())}, {dev:.2e}", dev < 1e-9 and off.sum() == 178)
    rel = d.loc[off, "mpra_epsilon_siraj_released"] * d.loc[off, "siraj_recode_sign"]
    chk("sign-fix in use: mpra_epsilon == recode_sign * released (max|diff|)", float((rel - d.loc[off, "mpra_epsilon"]).abs().max()),
        (rel - d.loc[off, "mpra_epsilon"]).abs().max() < 1e-9)
    eps_fc = d["activity_altalt"] - d["activity_altref"] - d["activity_refalt"] + d["activity_refref"]
    r178 = np.corrcoef(eps_fc[off], d.loc[off, "mpra_epsilon"])[0, 1]
    chk("REPRODUCE: Pearson(eps_log2FC, eps_official) on 178 official rows", round(float(r178), 4), abs(r178 - 0.977) < 0.005)
    rall = np.corrcoef(eps_fc, eps_recon)[0, 1]
    chk("Pearson(eps_log2FC, eps_skew) on all 9,978 rows", round(float(rall), 4))
    dev_int = float((eps_recon - d["int_log2Skew_meta"]).abs().max())
    chk("info: |aa-ar-ra (skew metas) - separately metaed int_log2Skew_meta| max", round(dev_int, 4))

    # Siraj unit-level significance (haplos_master_table; window rows -> unit)
    hm = pd.read_csv(p("siraj_haplos_master"), sep="\t",
                     usecols=["v1", "v2", "cell_type", "beta", "se", "pval", "fdr", "beta2", "se2", "fdr2", "n_oligo",
                              "cts_beta", "cts_se", "cts_fdr", "cts_beta2", "cts_fdr2", "cts_n_oligo",
                              "any_active_update", "int_emVar_meta_new"])
    hm["cell_type"] = hm["cell_type"].map(CT_CANON)
    hm["key"] = hg19_key(hm["v1"]) + "|" + hg19_key(hm["v2"]) + "|" + hm["cell_type"]
    agg = hm.groupby("key").agg(siraj_beta=("beta", "first"), siraj_se=("se", "first"), siraj_fdr_nlog10=("fdr", "first"),
                                siraj_beta2=("beta2", "first"), siraj_fdr2_nlog10=("fdr2", "first"), n_oligo=("n_oligo", "first"),
                                cts_beta=("cts_beta", "first"), cts_fdr_nlog10=("cts_fdr", "first"),
                                cts_beta2=("cts_beta2", "first"), cts_fdr2_nlog10=("cts_fdr2", "first"),
                                cts_n_oligo=("cts_n_oligo", "first"),
                                any_active_unit=("any_active_update", "max"),
                                siraj_unit_nonadditive=("int_emVar_meta_new", "max")).reset_index()
    d = d.merge(agg, on="key", how="left", validate="one_to_one")
    chk("units with Siraj unit-level stats (haplos_master)", int(d["siraj_beta"].notna().sum()))
    chk("Siraj unit-level non-additive units (any window int_emVar_meta_new)", int(d["siraj_unit_nonadditive"].fillna(False).sum()))
    chk("benchmark official flag implies unit-level flag", int((d["siraj_non_additive_flag"] & ~d["siraj_unit_nonadditive"].fillna(False).astype(bool)).sum()),
        (d["siraj_non_additive_flag"] & ~d["siraj_unit_nonadditive"].fillna(False).astype(bool)).sum() == 0)

    # benchmark membership
    cs = pd.read_csv(p("common_sets_dir") / "siraj_pairs.tsv", sep="\t")
    cs["cell_type"] = cs["cell_type"].map(CT_CANON)
    d = d.merge(cs[["pair_id", "variant1", "variant2", "cell_type", "I_exp_official", "is_nonadditive"]],
                on=["variant1", "variant2", "cell_type"], how="left", validate="one_to_one")
    d["in_common_set"] = d["pair_id"].notna()
    d["is_t2"] = d["in_common_set"] & d["is_nonadditive"].fillna(False).astype(bool) & d["I_exp_official"].notna()
    chk("common-set rows covered (of 8,311)", int(d["in_common_set"].sum()), d["in_common_set"].sum() == 8311)
    chk("T2 rows covered (of 143)", int(d["is_t2"].sum()), d["is_t2"].sum() == 143)
    dev = float((d.loc[d["is_t2"], "I_exp_official"] - eps_recon[d["is_t2"]]).abs().max())
    chk("T2: I_exp_official (common set) == anchored reconstruction", dev, dev < 1e-9)
    d["coord_pair"] = d["variant1"] + "|" + d["variant2"]
    t3 = d.loc[d["in_common_set"], "coord_pair"].nunique()
    chk("T3 coordinate pairs covered (of 2,164)", int(t3), t3 == 2164)
    t3pos = d.loc[d["in_common_set"] & d["is_nonadditive"].fillna(False).astype(bool), "coord_pair"].nunique()
    chk("T3 positive coordinate pairs", int(t3pos), t3pos == 143)

    # locus groups (pair edges + frozen probe locus groups + 1 kb proximity), folds
    folds = pd.read_csv(p("probe_folds_siraj"), sep="\t")
    lg = dict(zip(folds["variant_id"], folds["locus_group"]))
    d["locus_id"] = locus_components(d["variant1"], d["variant2"], lg, int(CFG["grouping"]["proximity_bp"]))
    d["locus_id"] = "siraj_L" + d["locus_id"].astype(str)
    d["frozen_locus_group"] = d["variant1"].map(lg)
    d["outer_fold"] = assign_folds(d["locus_id"].to_numpy(), CFG["cv"]["n_outer"], SEED)
    chk("locus components", int(d["locus_id"].nunique()))
    chk("max units in one locus component", int(d["locus_id"].value_counts().max()))
    chk("each coordinate pair in one fold", int(d.groupby("coord_pair")["outer_fold"].nunique().max()),
        d.groupby("coord_pair")["outer_fold"].nunique().max() == 1)
    chk("each frozen locus group in one fold", int(d.dropna(subset=["frozen_locus_group"]).groupby("frozen_locus_group")["outer_fold"].nunique().max()),
        d.dropna(subset=["frozen_locus_group"]).groupby("frozen_locus_group")["outer_fold"].nunique().max() == 1)
    chk("fold sizes", d["outer_fold"].value_counts().sort_index().tolist())

    base = pd.DataFrame({
        "dataset": "siraj", "unit_id": d["key"], "pair_id": d["pair_id"], "coord_pair": d["coord_pair"], "locus_id": d["locus_id"],
        "frozen_locus_group": d["frozen_locus_group"], "outer_fold": d["outer_fold"], "cell_type": d["cell_type"],
        "variant1": d["variant1"], "variant2": d["variant2"], "variant1_hg19": d["variant1_hg19"], "variant2_hg19": d["variant2_hg19"],
        "variant_distance": d["distance"], "epsilon_official": d["mpra_epsilon"], "is_nonadditive": d["is_nonadditive"].fillna(False).astype(bool),
        "siraj_non_additive_flag": d["siraj_non_additive_flag"], "siraj_unit_nonadditive": d["siraj_unit_nonadditive"].fillna(False).astype(bool),
        "in_common_set": d["in_common_set"], "is_t2": d["is_t2"], "eps_skew_all": eps_recon, "int_log2Skew_meta": d["int_log2Skew_meta"],
        "se_int": d["int_log2Skew_meta_SE"]})
    for c in ["siraj_beta", "siraj_se", "siraj_fdr_nlog10", "siraj_beta2", "siraj_fdr2_nlog10", "n_oligo", "cts_beta", "cts_fdr_nlog10",
              "cts_beta2", "cts_fdr2_nlog10", "cts_n_oligo", "any_active_unit"]:
        base[c] = d[c]
    for h in HAPS:
        base[f"fc_{h}"] = d[f"{SIRAJ_HAP_COL[h]}_log2FC_meta"]
        base[f"fc_se_{h}"] = d[f"{SIRAJ_HAP_COL[h]}_log2FC_meta_SE"]
    for h in ["10", "01", "11"]:
        base[f"skew_{h}"] = d[f"{SIRAJ_HAP_COL[h]}_log2Skew_meta"]
        base[f"skew_se_{h}"] = d[f"{SIRAJ_HAP_COL[h]}_log2Skew_meta_SE"]

    # anchored
    r = base["fc_00"].to_numpy()
    an = base.copy()
    an["representation"] = "anchored"
    an["y00"] = r
    for h in ["10", "01", "11"]:
        an[f"y{h}"] = r + base[f"skew_{h}"].to_numpy()
    var_d = base[[f"skew_se_{h}" for h in ["10", "01", "11"]]].to_numpy() ** 2
    S, v0raw = shared_ref_cov(var_d, base["se_int"].to_numpy() ** 2, base["fc_se_00"].to_numpy() ** 2)
    for k, v in cov_cols(S).items():
        an[k] = v
    an["v0_shared_ref_raw"] = v0raw
    chk("shared-REF model: fraction units with v0 in [0, min Var(d)] before clipping",
        round(float(((v0raw >= 0) & (v0raw <= var_d.min(1))).mean()), 4))
    an["epsilon_reconstructed"] = an["y11"] - an["y10"] - an["y01"] + an["y00"]
    dev = float((an.loc[off.values, "epsilon_reconstructed"] - an.loc[off.values, "epsilon_official"]).abs().max())
    chk("anchored y11-y10-y01+y00 == official eps on every official row", dev, dev < 1e-9)
    # log2fc
    fc = base.copy()
    fc["representation"] = "log2fc"
    for h in HAPS:
        fc[f"y{h}"] = base[f"fc_{h}"]
    Sf = np.zeros((len(fc), 4, 4))
    for i, h in enumerate(HAPS):
        Sf[:, i, i] = base[f"fc_se_{h}"].to_numpy() ** 2
    for k, v in cov_cols(Sf).items():
        fc[k] = v
    fc["epsilon_reconstructed"] = fc["y11"] - fc["y10"] - fc["y01"] + fc["y00"]
    # estimator disagreement per haplotype
    rows = []
    for h in HAPS:
        diff = an[f"y{h}"] - fc[f"y{h}"]
        rows.append({"haplotype": h, "pearson": float(np.corrcoef(an[f"y{h}"], fc[f"y{h}"])[0, 1]), "mean_diff": float(diff.mean()),
                     "rmse": float(np.sqrt((diff ** 2).mean())),
                     "spearman_absdiff_vs_ref_activity": float(pd.Series(diff.abs()).corr(an["y00"], method="spearman"))})
    pd.DataFrame(rows).to_csv(OUT / "estimator_haplotype_agreement.tsv", sep="\t", index=False)
    an.to_csv(OUT / "siraj_anchored.tsv.gz", sep="\t", index=False)
    fc.to_csv(OUT / "siraj_log2fc.tsv.gz", sep="\t", index=False)
    return an, fc


def build_abell():
    a = pd.read_csv(p("abell_pair_table"), sep="\t", low_memory=False)
    D = p("abell_supp_dir")
    t = {n: pd.read_csv(D / f"haplotype_{n}.txt", sep="\t") for n in ["Expression", "Allele1", "Allele2", "Allele3", "AlleleContrast"]}
    key = ["Pool", "VarID", "haploFlag.y", "pos.x", "pos.y", "geneID"]
    same = all((t[n][key].astype(str).values == t["Expression"][key].astype(str).values).all() for n in t)
    chk("Abell supplementary haplotype files row-aligned", same, same)
    m = pd.DataFrame({n: t[n]["log2FoldChange"] for n in t})
    for n in t:
        m[n + "_se"] = t[n]["lfcSE"]
        m[n + "_padj"] = t[n]["padj"]
    r8 = lambda x: x.round(8).astype(str)
    m["k"] = r8(m["Expression"]) + "|" + r8(m["Allele1"]) + "|" + r8(m["Allele2"]) + "|" + r8(m["Allele3"])
    a["k"] = r8(a["activity_expr"]) + "|" + r8(a["activity_var1"]) + "|" + r8(a["activity_var2"]) + "|" + r8(a["activity_joint"])
    j = a.merge(m.drop_duplicates("k"), on="k", how="left")
    ok = j["Expression_se"].notna()
    chk("Abell rows matched to a single supplementary row (of 2,038)", int(ok.sum()))
    chk("Abell unmatched rows are multi-allelic collapsed rows", j.loc[~ok, "source_rows_collapsed"].value_counts().to_dict(),
        (j.loc[~ok, "source_rows_collapsed"] > 1).all())
    dev = float((j["mpra_epsilon"] - (j["activity_joint"] - j["activity_var1"] - j["activity_var2"])).abs().max())
    chk("Abell eps == joint - var1 - var2", dev, dev < 1e-9)
    flag = (j["AlleleContrast_padj"] < .05) & ((j["Allele1_padj"] < .05) | (j["Allele2_padj"] < .05) | (j["Allele3_padj"] < .05))
    chk("Abell official rule reproduces 19 positives", int((flag == j["abell_non_additive_flag"]).sum()), (flag == j["abell_non_additive_flag"])[ok].all())
    j = j[ok].reset_index(drop=True)
    cs = pd.read_csv(p("common_sets_dir") / "abell_pairs.tsv", sep="\t")
    j = j.merge(cs[["pair_id", "variant1", "variant2", "cell_type", "is_nonadditive"]], on=["variant1", "variant2", "cell_type"],
                how="left", validate="one_to_one")
    j["in_common_set"] = j["pair_id"].notna()
    chk("Abell common-set rows covered (of 1,673)", int(j["in_common_set"].sum()))
    j["coord_pair"] = j["variant1"] + "|" + j["variant2"]
    j["locus_id"] = "abell_L" + pd.Series(locus_components(j["variant1"], j["variant2"], None, int(CFG["grouping"]["proximity_bp"]))).astype(str)
    j["outer_fold"] = assign_folds(j["locus_id"].to_numpy(), CFG["cv"]["n_outer"], SEED)
    outs = {}
    for variant, shift in [("abell_anchored", 0.0), ("abell_anchored_sumcoded", None)]:
        e = j["Expression"].to_numpy()
        A = j[["Allele1", "Allele2", "Allele3"]].to_numpy()
        r = e if shift is not None else e - A.sum(1) / 4.0     # sum-coded alternative: Expression = mean of 4 haplotypes
        b = pd.DataFrame({"dataset": "abell", "representation": variant, "unit_id": j["source_pair_id"].astype(str),
                          "pair_id": j["pair_id"], "coord_pair": j["coord_pair"], "locus_id": j["locus_id"], "outer_fold": j["outer_fold"],
                          "cell_type": "GM12878", "variant1": j["variant1"], "variant2": j["variant2"], "variant_distance": (j["pos2"] - j["pos1"]).abs(),
                          "epsilon_official": j["mpra_epsilon"], "is_nonadditive": j["abell_non_additive_flag"].astype(bool),
                          "in_common_set": j["in_common_set"], "is_t2": j["in_common_set"], "se_int": j["AlleleContrast_se"],
                          "abell_contrast_padj": j["AlleleContrast_padj"]})
        b["y00"] = r
        for h, c in zip(["10", "01", "11"], ["Allele1", "Allele2", "Allele3"]):
            b[f"y{h}"] = r + j[c].to_numpy()
        var_d = j[["Allele1_se", "Allele2_se", "Allele3_se"]].to_numpy() ** 2
        S, v0raw = shared_ref_cov(var_d, j["AlleleContrast_se"].to_numpy() ** 2, j["Expression_se"].to_numpy() ** 2)
        for k, v in cov_cols(S).items():
            b[k] = v
        b["v0_shared_ref_raw"] = v0raw
        b["epsilon_reconstructed"] = b["y11"] - b["y10"] - b["y01"] + b["y00"]
        dev = float((b["epsilon_reconstructed"] - b["epsilon_official"]).abs().max())
        chk(f"{variant}: reconstruction == official eps", dev, dev < 1e-9)
        b.to_csv(OUT / f"{variant}.tsv.gz", sep="\t", index=False)
        outs[variant] = b
    return outs


def main():
    an, fc = build_siraj()
    ab = build_abell()
    rows = []
    for name, d in [("siraj_anchored", an), ("siraj_log2fc", fc)] + list(ab.items()):
        for ct, g in d.groupby("cell_type"):
            e = g["epsilon_reconstructed"]
            off = g["epsilon_official"].notna()
            rows.append({"table": name, "cell_type": ct, "units": len(g), "coord_pairs": g["coord_pair"].nunique(),
                         "complete_4hap": int(g[["y00", "y10", "y01", "y11"]].notna().all(1).sum()),
                         "in_common_set": int(g["in_common_set"].sum()), "t2_units": int(g["is_t2"].sum()) if name.startswith("siraj") else np.nan,
                         "official_eps_rows": int(off.sum()),
                         "max_abs_dev_official": float((e[off] - g.loc[off, "epsilon_official"]).abs().max()) if off.any() else np.nan,
                         "pearson_eps_vs_official": float(np.corrcoef(e[off], g.loc[off, "epsilon_official"])[0, 1]) if off.sum() > 2 else np.nan,
                         "y00_median": float(g["y00"].median()), "y00_p05": float(g["y00"].quantile(.05)), "y00_p95": float(g["y00"].quantile(.95))})
    pd.DataFrame(rows).to_csv(TAB / "tableA_data_qc.tsv", sep="\t", index=False)
    ck = pd.DataFrame(checks)
    ck.to_csv(OUT / "stage1_checks.tsv", sep="\t", index=False)
    assert ck["pass"].all(), ck[~ck["pass"]]


if __name__ == "__main__":
    main()
