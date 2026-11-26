#!/usr/bin/env python
"""Rebuild the Abell et al. (2022) benchmark tables from the authors' published files.

This repository does not redistribute Abell et al.'s measured values. It ships value-free key tables
(`data/abell_keys/`): variant and pair identifiers, hg38 coordinates, locus groups, folds, and the row
numbers of each unit in the published files. This script downloads those files from
github.com/nsabell/mpra-v2 (tag v1.0), checks their SHA-256, and fills the values back in.

    python scripts/rebuild_abell.py                    # download into data/abell_source/ and rebuild
    python scripts/rebuild_abell.py --source-dir DIR   # use already-downloaded copies

Outputs (all git-ignored):
    data/benchmark/abell_single_variant.tsv.gz         T1 units
    data/benchmark/abell_pairs.tsv.gz                  T2/T3 units
    data/harmonized/abell_pair_level_table.hg38.tsv.gz harmonized pair table
    paper/linear_probing/labels/abell_single_labels.tsv.gz, abell_single_labels.v1.0.2.tsv.gz,
        abell_pair_labels.tsv.gz                       probe labels
    paper/linear_probing/qc/abell_v1.0.2_excluded_rows.tsv

Rules (see data/README.md):
  single variant  effect = mean of `log2FoldChange_allele` over the Supplementary Table S4 rows that lift
                  over to the hg38 variant; is_sig = any row with padj_allele < 0.05 and padj_expr < 0.05
  pairs           epsilon = mean of the AlleleContrast `log2FoldChange` over the pair's haplotype-model rows
                  (more than one row for 9 of the 2,038 pairs); activities likewise from Expression and
                  Allele1/2/3; non-additive = AlleleContrast padj < 0.05 and any Allele1/2/3 padj < 0.05 in
                  any of the pair's rows; padj columns are the minimum over the pair's rows.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ROOT / "data" / "abell_keys"
BASE_URL = "https://raw.githubusercontent.com/nsabell/mpra-v2/v1.0/"
SOURCES = {  # local name: (path in nsabell/mpra-v2 at tag v1.0, sha256)
    "SupplementaryTableS4.txt": ("supptables/SupplementaryTableS4.txt",
                                 "37cf624282854dafd903e2cb467367a0ce5cfb0cb1dcbf99d3b7c76a2de5e8ec"),
    "Allele1.txt": ("sumstats/haplotype/Allele1.txt", "c95650056fe0237154f7a96bac1aa7f29a60341e902d73c72a634e860fcebda1"),
    "Allele2.txt": ("sumstats/haplotype/Allele2.txt", "f5ca6928e01d791cbe996a36f0389f78e976ab76038626ffa1b7ce2233044e62"),
    "Allele3.txt": ("sumstats/haplotype/Allele3.txt", "301ac3a2089482014af10bbf52dadebaec04162b7e455a4c8a54aaf096b478ad"),
    "AlleleContrast.txt": ("sumstats/haplotype/AlleleContrast.txt",
                           "319847e9303672baad22e069aec424d88315ffb157277a6ac1d0c7fdbf9e4493"),
    "Expression.txt": ("sumstats/haplotype/Expression.txt", "e77539da89dccaa86815b03c03c78670083bbeddc7963103acaa26c6172bed04"),
}
# sha256 of the decompressed tables used for the paper (reported for comparison).
REFERENCE_SHA256 = {
    "data/benchmark/abell_single_variant.tsv.gz": "f421fa5f37ced201f36a6f25d315375136c655921b01298d2bf27bf140bf9384",
    "data/benchmark/abell_pairs.tsv.gz": "b7dc20af9dfc59b7386cc41ce5377b52fb8e187a8df6c60f937e5b79cd588005",
    "data/harmonized/abell_pair_level_table.hg38.tsv.gz": "f7f3d14348ef92399894ed415f2665c42503274d5041950e4328e39fdd3c75ef",
    "paper/linear_probing/labels/abell_single_labels.tsv.gz": "7ee52e553a9d4d4b1574f8233a5fd7e00cf91166ca43e8be2a6e4cb94a0e000c",
    "paper/linear_probing/labels/abell_single_labels.v1.0.2.tsv.gz": "59392d6ffe450a6db14b2eca3c0a9d9ec3a94b96f835eb8763e9f3543fab3ee4",
    "paper/linear_probing/labels/abell_pair_labels.tsv.gz": "3efa546d9053f2c0732c92d07cc88562740cd2b029d9d5bfd9f83cace671f73e",
    "paper/linear_probing/qc/abell_v1.0.2_excluded_rows.tsv": "af2df3725ab74db340da92c4e7c1848a6408aa26c9c2a3b79f84c43af5d4b721",
}
COLUMNS = {
    "single": ["variant_key", "cell_type", "effect", "is_sig", "locus_group", "fold"],
    "pairs": ["variant1", "variant2", "cell_type", "distance", "epsilon_official", "epsilon_activity",
              "is_nonadditive", "t2_target", "locus_group", "fold"],
    "harmonized": ["variant1", "variant2", "cell_type", "activity_expr", "activity_var1", "activity_var2",
                   "activity_joint", "mpra_epsilon", "abell_non_additive_flag", "abell_non_additive_padj", "pip1",
                   "pip2", "cre1", "cre2", "cre_source1", "cre_source2", "chrom1", "pos1", "ref1", "alt1", "chrom2",
                   "pos2", "ref2", "alt2", "pool", "gene_id", "source_pair_id", "source_rows_collapsed",
                   "variant1_hg19", "variant2_hg19", "liftover_status1", "liftover_status2", "liftover_strand1",
                   "liftover_strand2", "hg38_ref_check1", "hg38_ref_check2", "deprecated_joint_haplotype_flag",
                   "deprecated_joint_haplotype_padj", "abell_official_nonadditive_flag", "abell_interaction_padj",
                   "abell_interaction_effect_official", "abell_official_component_rows", "abell_any_haplotype_hit",
                   "abell_official_label_definition"],
    "labels": ["dataset", "variant_id", "chrom", "pos", "ref", "alt", "cell_type", "experimental_effect",
               "experimental_se", "qc_pass", "group_id", "fold", "padj_allele", "pvalue_allele", "baseMean_allele",
               "geneID", "varID", "pool"],
    "pair_labels": ["source_pair_id", "variant1", "variant2", "cell_type", "chrom1", "pos1", "ref1", "alt1", "chrom2",
                    "pos2", "ref2", "alt2", "mpra_epsilon", "abell_non_additive_flag", "abell_non_additive_padj",
                    "abell_official_nonadditive_flag", "abell_interaction_padj", "abell_interaction_effect_official",
                    "abell_any_haplotype_hit", "deprecated_joint_haplotype_flag", "deprecated_joint_haplotype_padj",
                    "source_rows_collapsed"],
    "excluded": ["variant_id", "cell_type", "pool", "geneID", "varID", "experimental_effect", "group_id", "fold",
                 "exclusion_reason"],
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_sources(src: Path) -> None:
    src.mkdir(parents=True, exist_ok=True)
    for name, (rel, digest) in SOURCES.items():
        p = src / name
        if not p.exists():
            print(f"downloading {BASE_URL}{rel}")
            urllib.request.urlretrieve(BASE_URL + rel, p)
        if sha256_file(p) != digest:
            sys.exit(f"{p}: SHA-256 does not match the v1.0 release file; delete it and re-run")


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", low_memory=False)


def write(df: pd.DataFrame, rel: str) -> None:
    out = ROOT / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    if rel.endswith(".gz"):
        df.to_csv(out, sep="\t", index=False, compression={"method": "gzip", "mtime": 0})
        with gzip.open(out, "rb") as fh:
            raw = fh.read()
    else:
        df.to_csv(out, sep="\t", index=False)
        raw = out.read_bytes()
    same = hashlib.sha256(raw).hexdigest() == REFERENCE_SHA256[rel]
    print(f"wrote {rel} ({len(df):,} rows): "
          + ("identical to the tables used in the paper" if same else "rebuilt (see data/README.md, \"Abell rebuild\")"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-dir", type=Path, default=ROOT / "data" / "abell_source")
    a = ap.parse_args()
    fetch_sources(a.source_dir)

    s4 = pd.read_csv(a.source_dir / "SupplementaryTableS4.txt", sep="\t", low_memory=False)
    hap = {k: read(a.source_dir / f"{k}.txt") for k in ["Allele1", "Allele2", "Allele3", "AlleleContrast", "Expression"]}

    # ---- single variants
    rows = read(KEYS / "abell_s4_rows.tsv.gz")
    s = s4.iloc[rows["s4_row"].to_numpy()].reset_index(drop=True)
    per_row = pd.DataFrame({"variant_key": rows["variant_key"], "effect": s["log2FoldChange_allele"],
                            "hit": (s["padj_allele"] < 0.05) & (s["padj_expr"] < 0.05)})
    agg = per_row.groupby("variant_key").agg(effect=("effect", "mean"), is_sig=("hit", "any"))
    sv = read(KEYS / "abell_single_variant.keys.tsv.gz").join(agg, on="variant_key")
    write(sv[COLUMNS["single"]], "data/benchmark/abell_single_variant.tsv.gz")

    for name in ["abell_single_labels", "abell_single_labels.v1.0.2"]:
        k = read(KEYS / f"{name}.keys.tsv.gz")
        v = s4.iloc[k["s4_row"].to_numpy()].reset_index(drop=True)
        k = k.assign(experimental_effect=v["log2FoldChange_allele"], experimental_se=v["lfcSE_allele"],
                     padj_allele=v["padj_allele"], pvalue_allele=v["pvalue_allele"],
                     baseMean_allele=v["baseMean_allele"])
        write(k[COLUMNS["labels"]], f"paper/linear_probing/labels/{name}.tsv.gz")
    k = read(KEYS / "abell_v1.0.2_excluded_rows.keys.tsv.gz")
    k["experimental_effect"] = s4["log2FoldChange_allele"].to_numpy()[k["s4_row"].to_numpy()]
    write(k[COLUMNS["excluded"]], "paper/linear_probing/qc/abell_v1.0.2_excluded_rows.tsv")

    # ---- pairs
    h = read(KEYS / "abell_pair_level_table.keys.tsv.gz")
    comp = [list(map(int, str(r).split(";"))) for r in h["hap_rows"]]
    col = lambda f, c: hap[f][c].to_numpy(float)
    mean = lambda f, c: np.array([col(f, c)[r].mean() for r in comp])
    pmin = lambda f: np.array([col(f, "padj")[r].min() for r in comp])
    sig = {f: col(f, "padj") < 0.05 for f in hap}
    official_row = sig["AlleleContrast"] & (sig["Allele1"] | sig["Allele2"] | sig["Allele3"])
    anyhit_row = sig["Allele1"] | sig["Allele2"] | sig["Allele3"]
    rowmax = lambda v: np.array([bool(v[r].any()) for r in comp])
    h["activity_expr"], h["activity_var1"] = mean("Expression", "log2FoldChange"), mean("Allele1", "log2FoldChange")
    h["activity_var2"], h["activity_joint"] = mean("Allele2", "log2FoldChange"), mean("Allele3", "log2FoldChange")
    h["mpra_epsilon"] = h["abell_interaction_effect_official"] = mean("AlleleContrast", "log2FoldChange")
    h["abell_official_nonadditive_flag"] = h["abell_non_additive_flag"] = rowmax(official_row)
    h["abell_interaction_padj"] = h["abell_non_additive_padj"] = pmin("AlleleContrast")
    h["abell_any_haplotype_hit"] = rowmax(anyhit_row)
    h["deprecated_joint_haplotype_flag"] = rowmax(sig["Allele3"])
    h["deprecated_joint_haplotype_padj"] = pmin("Allele3")
    write(h[COLUMNS["harmonized"]], "data/harmonized/abell_pair_level_table.hg38.tsv.gz")

    by_pair = h.set_index(["variant1", "variant2"])
    pl = read(KEYS / "abell_pair_labels.keys.tsv.gz")
    vals = [c for c in COLUMNS["pair_labels"] if c not in pl.columns]
    pl = pl.join(by_pair[vals], on=["variant1", "variant2"])
    write(pl[COLUMNS["pair_labels"]], "paper/linear_probing/labels/abell_pair_labels.tsv.gz")

    bp = read(KEYS / "abell_pairs.keys.tsv.gz")
    lookup = {}
    for (v1, v2), eps, flag in zip(by_pair.index, by_pair["mpra_epsilon"], by_pair["abell_official_nonadditive_flag"]):
        lookup[(v1, v2)] = lookup[(v2, v1)] = (eps, flag)
    got = [lookup[(v1, v2)] for v1, v2 in zip(bp["variant1"], bp["variant2"])]
    bp["epsilon_official"] = bp["epsilon_activity"] = bp["t2_target"] = [g[0] for g in got]
    bp["is_nonadditive"] = [bool(g[1]) for g in got]
    write(bp[COLUMNS["pairs"]], "data/benchmark/abell_pairs.tsv.gz")


if __name__ == "__main__":
    main()
