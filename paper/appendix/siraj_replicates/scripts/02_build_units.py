#!/usr/bin/env python3
"""Build the measurement units used by the replicate-reliability analyses (Appendix E.6-E.7).

Inputs (Siraj et al. 2026 Zenodo 15297965, data_preprocess.zip -> inputs/siraj_zenodo/):
  all_windows.txt.gz          per oligo-window x cell type x library DESeq2 estimates
                              (int_log2Skew = interaction contrast, int_log2SkewSE = its own SE)
  meta_windows.txt.gz         per pair x cell type fixed-effect meta across windows
                              (int_log2Skew_meta, int_log2Skew_meta_SE; windows independent)
  haplos_master_table.txt.gz  trait pairs (PIP>0.1, in a CRE) used by Siraj; adds the
                              empirical-window-covariance meta (beta/se), independent meta
                              (beta2/se2), cross-cell-type metas (cts_*), significance inputs,
                              and the activity-order recode (lowest_source)
  haplos_ints.txt.gz          the 180 interaction emVars; `diff` = released epsilon
Benchmark inputs:
  siraj_pair_level_table.hg38.tsv          hg19<->hg38 ids, mpra_epsilon (= haplos_ints diff)
  tables/common_sets/siraj_pairs.tsv       canonical benchmark rows (T2 = is_nonadditive & official eps)
  paper/linear_probing/splits/siraj_probe_folds.tsv  frozen locus_group (paper's bootstrap unit)

Outputs (results/units/):
  pair_cell_units.tsv   one row per (v1, v2, cell_type) in Siraj's trait-pair population
  window_units.tsv      one row per (construct, cell_type, library), all designed pairs, GM12878 excluded
  t2_units.tsv          the 143 T2 rows with official epsilon, recode sign and matched estimates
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

NC = (_PT / "siraj_replicates")
Z = NC / "inputs" / "siraj_zenodo"
PROJECT = _PROJECT_ROOT
OUT = NC / "results" / "units"
CT_MAP = {"HEPG2": "HepG2", "SKNSH": "SK-N-SH", "K562": "K562", "HCT116": "HCT116", "A549": "A549", "GM12878": "GM12878"}
PROX_BP = 1000  # variants closer than this (same chromosome) are put in one locus cluster


class DSU:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def fix_v(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace("chr:", "chr", regex=False)


def build_clusters(pairs: pd.DataFrame, hg19_to_group: dict) -> dict:
    """Connected components over variants: pair membership, shared frozen locus_group,
    and genomic proximity (< PROX_BP on hg19). Conservative (coarse) clustering."""
    dsu = DSU()
    for a, b in zip(pairs["v1"], pairs["v2"]):
        dsu.union(a, b)
    by_group = {}
    for v, g in hg19_to_group.items():
        by_group.setdefault(g, []).append(v)
    for vs in by_group.values():
        for v in vs[1:]:
            dsu.union(vs[0], v)
    allv = pd.Series(sorted(set(pairs["v1"]) | set(pairs["v2"])))
    parts = allv.str.split(":", expand=True)
    df = pd.DataFrame({"v": allv, "chrom": parts[0], "pos": parts[1].astype(int)}).sort_values(["chrom", "pos"])
    for _, g in df.groupby("chrom"):
        vs, ps = g["v"].to_numpy(), g["pos"].to_numpy()
        for i in range(1, len(vs)):
            if ps[i] - ps[i - 1] < PROX_BP:
                dsu.union(vs[i - 1], vs[i])
    roots = {v: dsu.find(v) for v in allv}
    codes = {r: f"cl{i:05d}" for i, r in enumerate(sorted(set(roots.values())))}
    return {v: codes[r] for v, r in roots.items()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------- hg19 <-> hg38 and frozen locus groups ----------------
    pt = pd.read_csv(PROJECT / "siraj_pair_level_table.hg38.tsv", sep="\t", low_memory=False)
    folds = pd.read_csv(_PAPER / "linear_probing/splits/siraj_probe_folds.tsv", sep="\t")
    lg = dict(zip(folds["variant_id"], folds["locus_group"]))
    h19_38 = {}
    for k in ["1", "2"]:
        h19_38.update(dict(zip(pt[f"variant{k}_hg19"], pt[f"variant{k}"])))
    hg19_to_group = {h19: lg[h38] for h19, h38 in h19_38.items() if h38 in lg}

    # ---------------- pair x cell units (Siraj trait-pair population) ----------------
    hm = pd.read_csv(Z / "haplos_master_table.txt.gz", sep="\t", low_memory=False)
    hm["v1"], hm["v2"] = fix_v(hm["v1"]), fix_v(hm["v2"])
    keep = ["v1", "v2", "cell_type", "distance", "beta", "se", "pval", "fdr", "beta2", "se2", "pval2", "fdr2", "n_oligo",
            "cts_beta", "cts_se", "cts_beta2", "cts_se2", "cts_fdr", "cts_fdr2", "cts_n_oligo",
            "any_active_update", "int_emVar_meta_new", "lowest_source",
            "altref_log2Skew_meta", "refalt_log2Skew_meta", "altalt_log2Skew_meta"]
    pc = hm[keep].drop_duplicates(["v1", "v2", "cell_type"]).copy()
    # consistency: every row of a (v1, v2, cell) group must carry the same meta values
    nun = hm.groupby(["v1", "v2", "cell_type"])[["beta", "se", "beta2", "se2", "lowest_source"]].nunique(dropna=False)
    assert (nun <= 1).all().all(), "meta columns vary within a pair x cell group"
    mw = pd.read_csv(Z / "meta_windows.txt.gz", sep="\t")
    mw["v1"], mw["v2"] = fix_v(mw["v1"]), fix_v(mw["v2"])
    pc = pc.merge(mw[["v1", "v2", "cell_type", "int_log2Skew_meta", "int_log2Skew_meta_SE", "int_log2Skew_meta_padj"]],
                  on=["v1", "v2", "cell_type"], how="left", validate="one_to_one")
    pc["cell_type"] = pc["cell_type"].map(CT_MAP)
    # recode sign: Siraj's released `diff` = s * (aa - ar - ra) with s = -1 when the lowest
    # haplotype (refref fixed at 0) is a single-alt haplotype (ar or ra).
    pc["recode_sign"] = np.where(pc["lowest_source"].isin(["ar", "ra"]), -1, 1)
    pc["int_meta_from_skews"] = pc["altalt_log2Skew_meta"] - pc["altref_log2Skew_meta"] - pc["refalt_log2Skew_meta"]
    pc["in_benchmark_pairtable"] = [(a, b) in set(zip(pt["variant1_hg19"], pt["variant2_hg19"])) for a, b in zip(pc["v1"], pc["v2"])]

    # ---------------- window units (all designed pairs, all libraries) ----------------
    aw = pd.read_csv(Z / "all_windows.txt.gz", sep="\t", low_memory=False)
    aw["v1"], aw["v2"] = fix_v(aw["v1"]), fix_v(aw["v2"])
    aw = aw[aw["cell_type"] != "GM12878"].copy()
    aw["cell_type"] = aw["cell_type"].map(CT_MAP)
    aw["construct"] = aw["v1"] + ";" + aw["v2"] + ";" + aw["center_variant"].astype(str) + ";" + aw["window"].astype(str)
    aw["plasmid_sqrt_sum"] = np.sqrt(aw[["mean_Plasmid_refref", "mean_Plasmid_altref", "mean_Plasmid_refalt", "mean_Plasmid_altalt"]].clip(lower=0)).sum(axis=1)
    wcols = ["construct", "v1", "v2", "cell_type", "library", "center_variant", "window", "distance", "int_log2Skew", "int_log2SkewSE",
             "plasmid_sqrt_sum", "mean_Plasmid_refref", "mean_Plasmid_altref", "mean_Plasmid_refalt", "mean_Plasmid_altalt",
             "mean_RNA_refref", "mean_RNA_altref", "mean_RNA_refalt", "mean_RNA_altalt", "any_active"]
    wu = aw[wcols].copy()
    trait_pairs = set(zip(pc["v1"], pc["v2"]))
    wu["in_trait_population"] = [(a, b) in trait_pairs for a, b in zip(wu["v1"], wu["v2"])]
    # Siraj's library-selection rule (best plasmid coverage) to get one estimate per construct x cell
    wu = wu.sort_values("plasmid_sqrt_sum", ascending=False)
    wu["is_best_library"] = ~wu.duplicated(["construct", "cell_type"])

    # ---------------- clusters ----------------
    allpairs = pd.concat([pc[["v1", "v2"]], wu[["v1", "v2"]]]).drop_duplicates()
    cl = build_clusters(allpairs, hg19_to_group)
    pc["cluster"] = pc["v1"].map(cl)
    wu["cluster"] = wu["v1"].map(cl)
    pc["frozen_locus_group"] = pc["v1"].map(hg19_to_group)

    # ---------------- T2 units ----------------
    cs = pd.read_csv(Path(str(_PROJECT_ROOT / "paper_outputs/tables/common_sets/siraj_pairs.tsv")), sep="\t")
    t2 = cs[cs["is_nonadditive"] & cs["I_exp_official"].notna()].copy()
    m38 = pt[["variant1", "variant2", "variant1_hg19", "variant2_hg19"]].drop_duplicates()
    t2 = t2.merge(m38, on=["variant1", "variant2"], how="left", validate="many_to_one")
    assert t2["variant1_hg19"].notna().all()
    t2 = t2.rename(columns={"variant1_hg19": "v1", "variant2_hg19": "v2"})
    t2 = t2.merge(pc, on=["v1", "v2", "cell_type"], how="left", validate="one_to_one")
    assert t2["beta"].notna().all(), "some T2 rows have no pair x cell meta"
    ints = pd.read_csv(Z / "haplos_ints.txt.gz", sep="\t")
    ints["v1"], ints["v2"] = fix_v(ints["v1"]), fix_v(ints["v2"])
    ints["cell_type"] = ints["cell_type"].map(CT_MAP)
    t2 = t2.merge(ints[["v1", "v2", "cell_type", "diff"]].rename(columns={"diff": "official_diff"}), on=["v1", "v2", "cell_type"], how="left")
    assert np.allclose(t2["official_diff"], t2["I_exp_official"], atol=1e-9), "official epsilon / cell type mismatch"
    t2["group_id"] = t2["variant1"].map(lg)
    assert t2["group_id"].notna().all() and (t2["variant2"].map(lg) == t2["group_id"]).all()
    # ref/alt-coded version of the T2 target (same magnitude, sign harmonised to S11-S10-S01+S00)
    t2["measured_epsilon_refalt"] = t2["recode_sign"] * t2["I_exp_official"]

    pc["is_t2_unit"] = [(a, b, c) in set(zip(t2["v1"], t2["v2"], t2["cell_type"])) for a, b, c in zip(pc["v1"], pc["v2"], pc["cell_type"])]
    pc["is_int_emvar_official"] = [(a, b, c) in set(zip(ints["v1"], ints["v2"], ints["cell_type"])) for a, b, c in zip(pc["v1"], pc["v2"], pc["cell_type"])]
    pc["pair_any_int_emvar"] = pc.groupby(["v1", "v2"])["int_emVar_meta_new"].transform("any")

    pc.to_csv(OUT / "pair_cell_units.tsv", sep="\t", index=False)
    wu.to_csv(OUT / "window_units.tsv.gz", sep="\t", index=False, compression="gzip")
    t2.to_csv(OUT / "t2_units.tsv", sep="\t", index=False)

    # ---------------- provenance printout ----------------
    print(f"pair x cell units: {len(pc)} rows, {pc[['v1','v2']].drop_duplicates().shape[0]} pairs, {pc['cluster'].nunique()} clusters")
    print(pc["cell_type"].value_counts().to_dict())
    print(f"window units: {len(wu)} rows; best-library rows {int(wu['is_best_library'].sum())}; in trait population {int(wu['in_trait_population'].sum())}")
    print(f"T2 units: {len(t2)}; frozen groups {t2['group_id'].nunique()}; recode sign -1: {int((t2['recode_sign'] < 0).sum())}")
    print("T2 cell types:", t2["cell_type"].value_counts().to_dict())
    d = (t2["measured_epsilon_refalt"] - t2["int_log2Skew_meta"]).abs()
    print(f"T2 |s*official - int_log2Skew_meta|: median {d.median():.4f}, max {d.max():.4f}")
    print(f"T2 corr(official, ref/alt-coded): pearson {np.corrcoef(t2['I_exp_official'], t2['measured_epsilon_refalt'])[0,1]:.3f}")


if __name__ == "__main__":
    main()
