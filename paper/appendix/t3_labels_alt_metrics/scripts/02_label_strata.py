#!/usr/bin/env python3
"""Appendix E.6 / Table E4: how reliable are T3 negatives?

Siraj's official call (haplos_preprocess.R, Zenodo 15297965) for a pair x cell is
    any_active_update  AND  OR over 4 meta-analyses [ q < 0.05 AND |beta| > 0.25 AND n_oligo > 1 ]
(4 metas = {within-cell, across-cell} x {empirical window covariance, independent windows}).
A pair is positive if called in any cell. So a T3 "negative" is any of:
  N_inactive    no diplotype active in any of the pair's benchmark cells -> cannot be called by construction
  N_nearmiss    active; some active cell x meta has nominal p < 0.05 (fails the effect-size or FDR gate)
  N_additive    active; not near-miss; in EVERY active cell the primary-meta 95% CI lies inside (-0.25, 0.25)
                (equivalence/TOST at the paper's own effect threshold) -> confidently additive
  N_inconcl     active; neither near-miss nor confidently additive (CI too wide)
Sensitivity: N_additive_strict additionally requires the CI inside +-0.25 for all 4 metas.

Analyses (Siraj, both readouts, 5 models + 1/distance, 2,000 locus-group cluster bootstraps):
  A. AUROC of positives vs each negative stratum (and vs all active negatives); model - distance differences.
  B. AUROC near-miss vs confidently additive negatives (do models rank weak interactions above additive pairs?).
  C. Label-threshold sweep: re-call labels with q in {0.01,0.05,0.1,0.2} x |beta| in {0,0.1,0.25,0.4,0.5},
     with/without the activity gate; AUROC + Kendall tau of the model ordering vs the official labels.
  D. Graded target, no binarisation: Spearman(score, pair max |beta|) and Spearman(score, pair max |z|), all/active.
Abell (secondary, 19 positives): strata from the published gate (any haplotype hit) and AlleleContrast padj.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, norm, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_gk import PREDICTORS, auroc, auroc_w, ci, cluster_weights  # noqa: E402

D = (_PT / "t3_labels_alt_metrics")
R = D / "results"
W = _PROJECT_ROOT
PC = _PT / "siraj_replicates/results/units/pair_cell_units.tsv"
PT = W / "siraj_pair_level_table.hg38.tsv"
HM = _PT / "siraj_replicates/inputs/siraj_zenodo/haplos_master_table.txt.gz"
ABELL = _PT / "pair_haplotype/zero_shot/abell/ground_truth/abell_pair_level_table.hg38.tsv"
CTN = {"HEPG2": "HepG2", "HepG2": "HepG2", "SKNSH": "SK-N-SH", "SK-N-SH": "SK-N-SH", "K562": "K562",
       "HCT116": "HCT116", "A549": "A549"}
METAS = [("beta", "se", "pval", "fdr", "n_oligo"), ("beta2", "se2", "pval2", "fdr2", "n_oligo"),
         ("cts_beta", "cts_se", None, "cts_fdr", "cts_n_oligo"), ("cts_beta2", "cts_se2", None, "cts_fdr2", "cts_n_oligo")]
READOUTS = ["zs", "lp"]


def nominal_p(beta, se):
    return 2 * norm.sf(np.abs(beta / se))


def call(pc: pd.DataFrame, q: float, eff: float, gate: bool = True) -> np.ndarray:
    hit = np.zeros(len(pc), bool)
    for b, s, _, f, n in METAS:
        hit |= (pc[f].to_numpy() > -np.log10(q)) & (pc[b].abs().to_numpy() > eff) & (pc[n].to_numpy() > 1)
    if gate:
        hit &= pc["any_active_update"].astype(bool).to_numpy()
    return hit


def boot_auc(y, scores: dict, Wb) -> dict:
    out = {}
    for k, s in scores.items():
        out[k] = (auroc(y, s), auroc_w(y, s, Wb))
    return out


def summarise(rows, name, y, pair, Wb, extra=None):
    for r in READOUTS:
        scores = {p: pair[f"{r}_{p}"].to_numpy() for p in PREDICTORS}
        res = boot_auc(y, scores, Wb)
        for p in PREDICTORS:
            pt, bs = res[p]
            lo, hi = ci(bs)
            d_pt = pt - res["distance"][0]
            dlo, dhi = ci(bs - res["distance"][1])
            rows.append(dict(comparison=name, readout=r, predictor=p, n_pos=int(y.sum()), n_neg=int((~y).sum()),
                             auroc=pt, ci_lo=lo, ci_hi=hi, minus_distance=d_pt, md_ci_lo=dlo, md_ci_hi=dhi, **(extra or {})))


def siraj() -> None:
    pair = pd.read_csv(R / "t3_pair_scores_siraj.tsv", sep="\t")
    cell = pd.read_csv(R / "t3_pair_cell_zs_siraj.tsv", sep="\t")
    cell["cell_type"] = cell["cell_type"].map(CTN)
    assert cell["cell_type"].notna().all()
    pt = pd.read_csv(PT, sep="\t", usecols=["variant1", "variant2", "variant1_hg19", "variant2_hg19"], low_memory=False).drop_duplicates()
    h = {}
    for a, b, a19, b19 in pt.itertuples(index=False):
        h[a], h[b] = a19, b19
    cell["h1"], cell["h2"] = cell["variant1"].map(h), cell["variant2"].map(h)
    assert cell[["h1", "h2"]].notna().all().all()
    pc = pd.read_csv(PC, sep="\t")
    pc["cell_type"] = pc["cell_type"].map(CTN)
    key = lambda a, b, c: "|".join(sorted((a, b))) + "|" + c  # noqa: E731
    pc["k"] = [key(a, b, c) for a, b, c in zip(pc["v1"], pc["v2"], pc["cell_type"])]
    # Siraj evaluates the activity gate (and hence int_emVar_meta_new) per window row of haplos_master_table;
    # pair_cell_units kept the first row only. Use ANY over rows, as Siraj's pair-level call does.
    hm = pd.read_csv(HM, sep="\t", low_memory=False, usecols=["v1", "v2", "cell_type", "any_active_update", "int_emVar_meta_new"])
    for c in ("v1", "v2"):
        hm[c] = hm[c].astype(str).str.replace("chr:", "chr", regex=False)
    hm["cell_type"] = hm["cell_type"].map(CTN)
    hm["k"] = [key(a, b, c) for a, b, c in zip(hm["v1"], hm["v2"], hm["cell_type"])]
    hm["any_active_update"] = hm["any_active_update"].astype(str).str.lower().isin(["true", "1"])
    hm["int_emVar_meta_new"] = hm["int_emVar_meta_new"].astype(str).str.lower().isin(["true", "1"])
    hag = hm.groupby("k")[["any_active_update", "int_emVar_meta_new"]].any()
    n_changed = int((pc.set_index("k")["any_active_update"].astype(bool) != hag["any_active_update"].reindex(pc["k"]).values).sum())
    print(f"activity flag: first-row vs any-row differs for {n_changed} of {len(pc)} pair x cell units")
    pc = pc.drop(columns=["any_active_update", "int_emVar_meta_new"]).merge(hag, left_on="k", right_index=True, how="left", validate="one_to_one")
    assert pc["any_active_update"].notna().all()
    pc[["v1", "v2", "cell_type", "k", "any_active_update", "int_emVar_meta_new"]].to_csv(R / "siraj_pair_cell_activity_anyrow.tsv", sep="\t", index=False)
    cell["k"] = [key(a, b, c) for a, b, c in zip(cell["h1"], cell["h2"], cell["cell_type"])]
    assert pc["k"].is_unique
    m = cell.merge(pc.drop(columns=["cell_type"]), on="k", how="left", validate="many_to_one")
    print(f"canonical pair x cell rows: {len(m)}; with Siraj stats: {int(m['beta'].notna().sum())}")
    assert m["beta"].notna().all(), "some canonical rows lack Siraj pair x cell statistics"

    # ---- per pair x cell evidence ----
    act = m["any_active_update"].astype(bool).to_numpy()
    called = call(m, 0.05, 0.25)
    m["called"] = called
    nom = np.zeros(len(m), bool)
    for b, s, _, _, _ in METAS:
        nom |= nominal_p(m[b].to_numpy(), m[s].to_numpy()) < 0.05
    m["nominal_active"] = nom & act
    m["equiv_primary"] = (m["beta"].abs() + 1.96 * m["se"]) < 0.25
    eq4 = np.ones(len(m), bool)
    for b, s, _, _, _ in METAS:
        eq4 &= (m[b].abs() + 1.96 * m[s]).to_numpy() < 0.25
    m["equiv_all4"] = eq4
    m["absz_primary"] = (m["beta"] / m["se"]).abs()
    m["absbeta_primary"] = m["beta"].abs()

    g = m.groupby("pkey")
    pe = pd.DataFrame({
        "active_any": g["any_active_update"].apply(lambda x: bool(x.astype(bool).any())),
        "called_any": g["called"].any(),
        "label_cellset": g["label_epistatic"].max().astype(bool),
        "nearmiss": g["nominal_active"].any(),
        "n_active_cells": g["any_active_update"].apply(lambda x: int(x.astype(bool).sum())),
        "max_absbeta": g["absbeta_primary"].max(),
        "max_absz": g["absz_primary"].max(),
    })
    # equivalence must hold in every ACTIVE cell
    ea = m[m["any_active_update"].astype(bool)].groupby("pkey")
    pe["equiv_primary_all_active"] = ea["equiv_primary"].all().reindex(pe.index).fillna(False).astype(bool)
    pe["equiv_all4_all_active"] = ea["equiv_all4"].all().reindex(pe.index).fillna(False).astype(bool)
    pe["official_rowflag_any"] = g["int_emVar_meta_new"].any()
    pe["max_absbeta_active"] = ea["absbeta_primary"].max().reindex(pe.index)
    pe["max_absz_active"] = ea["absz_primary"].max().reindex(pe.index)
    pair = pair.merge(pe, left_on="pkey", right_index=True, how="left", validate="one_to_one")
    y = pair["label"].to_numpy(bool)

    # ---- label concordance: official released flag vs re-derivation on benchmark cells ----
    conc = pd.crosstab(pair["label"], pair["called_any"], rownames=["official_label"], colnames=["rederived_on_benchmark_cells"])
    print(conc)
    print(pd.crosstab(pair["label"], pair["official_rowflag_any"], rownames=["official_label"], colnames=["siraj_row_flag_on_benchmark_cells"]))
    conc.to_csv(R / "siraj_label_rederivation_crosstab.tsv", sep="\t")

    def stratum(r):
        if r.label:
            return "positive"
        if not r.active_any:
            return "N_inactive"
        if r.nearmiss:
            return "N_nearmiss"
        if r.equiv_primary_all_active:
            return "N_additive"
        return "N_inconclusive"
    pair["stratum"] = pair.apply(stratum, axis=1)
    pair["additive_strict"] = (pair["stratum"] == "N_additive") & pair["equiv_all4_all_active"]
    pair.to_csv(R / "siraj_pair_strata.tsv", sep="\t", index=False)
    comp = (pair.groupby("stratum").agg(n=("pkey", "size"), median_distance=("distance", "median"),
                                        frac_le10bp=("distance", lambda d: float((d <= 10).mean())),
                                        median_max_absbeta=("max_absbeta", "median"), median_max_absz=("max_absz", "median"),
                                        median_n_active_cells=("n_active_cells", "median"))
            .reindex(["positive", "N_inactive", "N_nearmiss", "N_inconclusive", "N_additive"]))
    comp.loc["N_additive_strict(all 4 metas)"] = [int(pair["additive_strict"].sum())] + [np.nan] * 5
    print(comp)
    comp.to_csv(R / "siraj_strata_composition.tsv", sep="\t")

    # ---- A/B: AUROC per stratum ----
    rows = []
    groups = pair["locus_group"].to_numpy()
    st = pair["stratum"].to_numpy()

    def sub(mask_neg, name, pos_mask=None):
        pos = (st == "positive") if pos_mask is None else pos_mask
        keep = pos | mask_neg
        sp = pair[keep].reset_index(drop=True)
        yy = pos[keep]
        Wb = cluster_weights(groups[keep])
        summarise(rows, name, yy, sp, Wb)

    sub(np.ones(len(pair), bool) & (st != "positive"), "all negatives (paper)")
    sub(st == "N_inactive", "vs inactive negatives")
    sub(np.isin(st, ["N_nearmiss", "N_inconclusive", "N_additive"]), "vs active negatives")
    sub(st == "N_nearmiss", "vs near-miss negatives")
    sub(st == "N_inconclusive", "vs inconclusive negatives")
    sub(st == "N_additive", "vs confidently additive negatives")
    sub(pair["additive_strict"].to_numpy(), "vs confidently additive (all 4 metas)")
    sub(st == "N_additive", "near-miss vs confidently additive", pos_mask=(st == "N_nearmiss"))
    a = pd.DataFrame(rows)
    a.to_csv(R / "siraj_auroc_by_negative_stratum.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 250):
        print(a.round(3).to_string(index=False))

    # ---- C: threshold sweep (re-called labels on the benchmark cells) ----
    sw = []
    official = {}
    for r in READOUTS:
        official[r] = [auroc(y, pair[f"{r}_{p}"]) for p in PREDICTORS]
    for gate in (True, False):
        for q in (0.01, 0.05, 0.1, 0.2):
            for eff in (0.0, 0.1, 0.25, 0.4, 0.5):
                m["_c"] = call(m, q, eff, gate)
                lab = m.groupby("pkey")["_c"].any().reindex(pair["pkey"]).to_numpy(bool)
                if lab.sum() < 10 or (~lab).sum() < 10:
                    continue
                for r in READOUTS:
                    aucs = [auroc(lab, pair[f"{r}_{p}"]) for p in PREDICTORS]
                    tau = kendalltau(aucs[:5], official[r][:5])[0]
                    for p, v in zip(PREDICTORS, aucs):
                        sw.append(dict(activity_gate=gate, q=q, min_abs_effect=eff, readout=r, predictor=p,
                                       n_pos=int(lab.sum()), prevalence=float(lab.mean()), auroc=v,
                                       jaccard_with_official=float((lab & y).sum() / (lab | y).sum()),
                                       model_order_kendall_tau_vs_official=tau))
    sw = pd.DataFrame(sw)
    sw.to_csv(R / "siraj_label_threshold_sweep.tsv", sep="\t", index=False)
    piv = sw[sw.readout == "zs"].pivot_table(index=["activity_gate", "q", "min_abs_effect", "n_pos"], columns="predictor", values="auroc")
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print(piv[PREDICTORS].round(3))

    # ---- D: graded targets (no binarisation) ----
    gr = []
    Wb_all = cluster_weights(groups, n_boot=1000)
    for tname, col, mask in [("max |eps| (primary meta), all pairs", "max_absbeta", np.ones(len(pair), bool)),
                             ("max |z| (primary meta), all pairs", "max_absz", np.ones(len(pair), bool)),
                             ("max |eps| over active cells, active pairs", "max_absbeta_active", pair["active_any"].to_numpy(bool)),
                             ("max |z| over active cells, active pairs", "max_absz_active", pair["active_any"].to_numpy(bool))]:
        t = pair.loc[mask, col].to_numpy()
        for r in READOUTS:
            for p in PREDICTORS:
                s = pair.loc[mask, f"{r}_{p}"].to_numpy()
                rho = spearmanr(s, t)[0]
                # cluster bootstrap via resampled index
                gsub = groups[mask]
                codes, uq = pd.factorize(gsub)
                rng = np.random.default_rng(7)
                members = [np.flatnonzero(codes == i) for i in range(len(uq))]
                bs = []
                for _ in range(500):
                    idx = np.concatenate([members[i] for i in rng.integers(0, len(uq), len(uq))])
                    bs.append(spearmanr(s[idx], t[idx])[0])
                lo, hi = ci(bs)
                gr.append(dict(target=tname, readout=r, predictor=p, n=int(mask.sum()), spearman=rho, ci_lo=lo, ci_hi=hi))
    del Wb_all
    gr = pd.DataFrame(gr)
    gr.to_csv(R / "siraj_graded_target_spearman.tsv", sep="\t", index=False)
    print(gr.round(3).to_string(index=False))


def abell() -> None:
    pair = pd.read_csv(R / "t3_pair_scores_abell.tsv", sep="\t")
    ab = pd.read_csv(ABELL, sep="\t", low_memory=False)
    ab["pkey"] = ["|".join(sorted((a, b))) for a, b in zip(ab["variant1"], ab["variant2"])]
    ag = ab.groupby("pkey").agg(gate=("abell_any_haplotype_hit", lambda x: bool(x.astype(str).str.lower().isin(["true", "1"]).any())),
                                padj=("abell_interaction_padj", "min"))
    pair = pair.merge(ag, left_on="pkey", right_index=True, how="left", validate="one_to_one")
    assert pair["gate"].notna().all()

    def stratum(r):
        if r.label:
            return "positive"
        if not r.gate:
            return "N_no_haplotype_hit"
        if r.padj < 0.5:
            return "N_hit_padj<0.5"
        return "N_hit_padj>=0.5"
    pair["stratum"] = pair.apply(stratum, axis=1)
    print(pair["stratum"].value_counts())
    pair.to_csv(R / "abell_pair_strata.tsv", sep="\t", index=False)
    rows = []
    st = pair["stratum"].to_numpy()
    for name, negs in [("all negatives (paper)", st != "positive"), ("vs no-hit negatives", st == "N_no_haplotype_hit"),
                       ("vs hit negatives", np.isin(st, ["N_hit_padj<0.5", "N_hit_padj>=0.5"])),
                       ("vs hit, padj>=0.5 negatives", st == "N_hit_padj>=0.5")]:
        keep = (st == "positive") | negs
        sp = pair[keep].reset_index(drop=True)
        summarise(rows, name, (st == "positive")[keep], sp, cluster_weights(pair["locus_group"].to_numpy()[keep]))
    a = pd.DataFrame(rows)
    a.to_csv(R / "abell_auroc_by_negative_stratum.tsv", sep="\t", index=False)
    print(a.round(3).to_string(index=False))


if __name__ == "__main__":
    siraj()
    abell()
