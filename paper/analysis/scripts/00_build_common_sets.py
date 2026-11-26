#!/usr/bin/env python
"""Canonical evaluation sets -- the single source of truth for every figure
and table. A unit enters a set only if ALL 5 models have a zero-shot AND a
linear-probing prediction for it (track models also need a modality-balanced
DNase/H3K score, used by Figure 1), plus ground truth. Pair sets additionally
require both constituent single variants to be in the matching single-variant
set, so matched T1-vs-T2 comparisons need no further filtering.

Units: Abell single variant = variant (GM12878); Siraj single variant =
(variant, cell type); pairs = (variant1, variant2, cell type) rows.

Ground truth: Abell hits = wide S4 table, padj_allele<0.05 & padj_expr<0.05
in any pool; Abell effect = mean log2FoldChange_allele across pools. Siraj
effect = log2Skew, significance = emVar. Pair positives = official
non-additive flags (Abell 19, Siraj 178 rows before coverage filtering).

Writes tables/common_sets/{abell,siraj}_{single_variant,pairs}.tsv.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from common_sets import glm_probe_layer
from common import (
    MODEL_ORDER,
    PREDICTION_TABLES,
    PROJECT,
    SHARE,
    TABLES,
    add_variant_key,
    load_pair_interactions,
    load_single_ground_truth,
    normalize_cell_type_column,
    read_table,
)

OUT_DIR = TABLES / "common_sets"
TRACK_MODELS = ["enformer", "borzoi", "alphagenome"]
SEQ_MODELS = ["nt", "evo2"]
LP_PAIR_ROOT = PREDICTION_TABLES / "pair_haplotype/linear_probing"
CHUNK = 500_000


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


primary = load_script("primary_mb", "26_primary_modality_balanced_correlations.py")
fixed = load_script("fixed_tracksets", "17_fixed_tracksets_significant_only.py")


def pkey(a, b):
    return tuple(sorted((a, b)))


def stable_pair_id(dataset, a, b):
    canonical = "||".join(sorted((a, b)))
    return f"{dataset}_pair_{hashlib.sha256(canonical.encode()).hexdigest()[:20]}"


# ---------------------------------------------------------------- single variant

def sv_ground_truth(dataset):
    if dataset == "abell":
        s4 = pd.read_csv(
            PROJECT / "share/abell_mpra_hg38_full/abell_supp_table_s4_single_variant_effects.hg38.full.wide.tsv.gz",
            sep="\t",
        )
        s4["variant_key"] = s4["hg38_chrom"] + ":" + s4["hg38_pos"].astype(str) + ":" + s4["hg38_ref"] + ":" + s4["hg38_alt"]
        s4["hit"] = (s4["padj_allele"] < 0.05) & (s4["padj_expr"] < 0.05)
        gt = s4.groupby("variant_key").agg(
            experimental_effect=("log2FoldChange_allele", "mean"), is_sig=("hit", "any")
        ).reset_index()
        gt["cell_type"] = "GM12878"
    else:
        g = load_single_ground_truth("siraj")
        gt = g[["variant_key", "cell_type", "experimental_effect"]].copy()
        gt["is_sig"] = g["emVar"] == 1
    return gt.dropna(subset=["experimental_effect"])


def zs_track_keys(dataset, model):
    df = read_table(SHARE / "single_variant" / "zero_shot" / dataset / model / "variant_summary.tsv")
    df = normalize_cell_type_column(df)
    df = add_variant_key(df).dropna(subset=["top_effect"])
    return set(zip(df["variant_key"], df["cell_type"]))


def zs_seq_keys(dataset, model):
    if dataset == "abell" and model == "nt":
        pred = fixed.load_nt_abell_predictions_patched()
    else:
        pred = fixed.load_sequence_only_predictions_corrected(dataset, model)
    return set(pred.dropna(subset=["prediction"])["variant_key"])


def lp_sv_keys(dataset, model):
    path = SHARE / "single_variant" / "linear_probing" / dataset / model / "prediction_unique.tsv.gz"
    keys = set()
    for chunk in pd.read_csv(path, sep="\t", usecols=["variant_id", "cell_type", "y_pred"], chunksize=2_000_000):
        chunk = normalize_cell_type_column(chunk.dropna(subset=["y_pred"]))
        if dataset == "abell":  # single cell type; NT/Evo2 files label it "ALL"
            chunk["cell_type"] = "GM12878"
        keys |= set(zip(chunk["variant_id"], chunk["cell_type"]))
    return keys


def modality_balanced_sv_keys(dataset):
    """{model: set((variant_key, cell_type))} with a usable DNase/H3K primary score."""
    single = primary.read_single_balanced(primary.SINGLE_FILES[dataset], dataset, CHUNK)
    single["variant_key"] = single["variant_id"].astype(str).str.rsplit("|", n=1).str[-1].str.replace(">", ":", regex=False)
    single = normalize_cell_type_column(single.dropna(subset=["primary_score"]))
    return {m: set(zip(g["variant_key"], g["cell_type"])) for m, g in single.groupby("model")}


def build_single_variant(dataset):
    gt = sv_ground_truth(dataset)
    keep = np.ones(len(gt), dtype=bool)
    vk_ct = list(zip(gt["variant_key"], gt["cell_type"]))
    mb = modality_balanced_sv_keys(dataset)
    for model in TRACK_MODELS:
        zs = zs_track_keys(dataset, model)
        keep &= np.array([k in zs and k in mb.get(model, set()) for k in vk_ct])
        print(f"[{dataset} SV] after {model} zero-shot+modality-balanced: {int(keep.sum())}")
    for model in SEQ_MODELS:
        zs = zs_seq_keys(dataset, model)
        keep &= gt["variant_key"].isin(zs).to_numpy()
        print(f"[{dataset} SV] after {model} zero-shot: {int(keep.sum())}")
    for model in MODEL_ORDER:
        lp = lp_sv_keys(dataset, model)
        keep &= np.array([k in lp for k in vk_ct])
        print(f"[{dataset} SV] after {model} linear-probe: {int(keep.sum())}")
    # Variant-level membership: a variant is in the set only if every one of
    # its measured cell-type rows qualifies (Abell has a single cell type).
    gt = gt.assign(_keep=keep)
    ok_variants = gt.groupby("variant_key")["_keep"].all()
    ok_variants = set(ok_variants[ok_variants].index)
    out = gt[gt["variant_key"].isin(ok_variants)].drop(columns="_keep").copy()
    out["is_sig_any"] = out.groupby("variant_key")["is_sig"].transform("any")
    print(f"[{dataset} SV] variant-level: {len(ok_variants)} variants ({len(out)} variant x cell-type rows), "
          f"{out.loc[out['is_sig_any'], 'variant_key'].nunique()} significant variants")
    out.insert(0, "dataset", dataset)
    return out


# ---------------------------------------------------------------- pairs

def best_lp_pair_layer(dataset, model):
    summary = pd.read_csv(LP_PAIR_ROOT / dataset / model / "pair_summary.tsv", sep="\t")
    task2 = summary[summary["metric_block"] == "task2_continuous"]
    return task2.loc[task2["spearman"].idxmax(), "layer"]


def lp_pair_track_keys(dataset, model):
    df = read_table(LP_PAIR_ROOT / dataset / model / "prediction_pair_row_level.tsv.gz")
    df = normalize_cell_type_column(df.dropna(subset=["epsilon_pred"]))
    if dataset == "abell":  # single cell type
        return {(pkey(a, b), "GM12878") for a, b in zip(df["variant1"], df["variant2"])}
    return {(pkey(a, b), ct) for a, b, ct in zip(df["variant1"], df["variant2"], df["cell_type"])}


def lp_pair_seq_keys(dataset, model, hash_map):
    df = read_table(LP_PAIR_ROOT / dataset / model / "prediction_pair_unique.tsv.gz")
    df = df[df["layer"] == glm_probe_layer(dataset, model)].dropna(subset=["epsilon_pred"])
    return {pkey(*hash_map[p]) for p in df["pair_id"] if p in hash_map}


def modality_balanced_pair_keys(dataset):
    out = {}
    for model in TRACK_MODELS:
        path = primary.PAIR_ROOT / dataset / model / "raw_all_scored_tracks_pair_long.tsv.gz"
        pb = primary.read_pair_balanced(path, dataset, model, CHUNK).dropna(subset=["primary_score"])
        pb = normalize_cell_type_column(pb)
        if dataset == "abell":  # single cell type
            pb["cell_type"] = "GM12878"
        out[model] = set(zip(pb["pair_id"], pb["cell_type"]))
    return out


def build_pairs(dataset, sv_set):
    df, _, _ = load_pair_interactions(dataset, siraj_truth_mode="full_activity_recode")
    df = normalize_cell_type_column(df)
    if dataset == "abell":
        df["cell_type"] = "GM12878"
    keep = df[[f"I_{m}" for m in MODEL_ORDER]].notna().all(axis=1).to_numpy()
    print(f"[{dataset} pairs] all 5 zero-shot: {int(keep.sum())} / {len(df)}")

    rows = [(pkey(a, b), ct) for a, b, ct in zip(df["variant1"], df["variant2"], df["cell_type"])]
    for model in TRACK_MODELS:
        lp = lp_pair_track_keys(dataset, model)
        keep &= np.array([r in lp for r in rows])
        print(f"[{dataset} pairs] after {model} linear-probe: {int(keep.sum())}")

    hash_map = {stable_pair_id(dataset, a, b): (a, b) for a, b in zip(df["variant1"], df["variant2"])}
    for model in SEQ_MODELS:
        lp = lp_pair_seq_keys(dataset, model, hash_map)
        keep &= np.array([r[0] in lp for r in rows])
        print(f"[{dataset} pairs] after {model} linear-probe: {int(keep.sum())}")

    mb = modality_balanced_pair_keys(dataset)
    pid_ct = list(zip(df["pair_id"], df["cell_type"]))
    for model in TRACK_MODELS:
        keep &= np.array([k in mb[model] for k in pid_ct])
        print(f"[{dataset} pairs] after {model} modality-balanced: {int(keep.sum())}")

    sv = set(zip(sv_set["variant_key"], sv_set["cell_type"]))
    keep &= np.array([(a, ct) in sv and (b, ct) in sv for a, b, ct in zip(df["variant1"], df["variant2"], df["cell_type"])])
    print(f"[{dataset} pairs] after constituent variants in SV set: {int(keep.sum())}")

    out = df.loc[keep, ["pair_id", "variant1", "variant2", "cell_type", "distance", "I_exp", "I_exp_fallback", "label_epistatic"]].copy()
    out = out.rename(columns={"I_exp": "I_exp_official", "label_epistatic": "is_nonadditive"})
    out.insert(0, "dataset", dataset)
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for dataset in ["abell", "siraj"]:
        sv = build_single_variant(dataset)
        sv.to_csv(OUT_DIR / f"{dataset}_single_variant.tsv", sep="\t", index=False)
        pairs = build_pairs(dataset, sv)
        pairs.to_csv(OUT_DIR / f"{dataset}_pairs.tsv", sep="\t", index=False)
        print(
            f"== {dataset}: single variant {sv['variant_key'].nunique()} variants / {len(sv)} rows "
            f"(sig variants={sv.loc[sv['is_sig_any'], 'variant_key'].nunique()}, sig rows={int(sv['is_sig'].sum())}); "
            f"pairs n={len(pairs)} (non-additive={int(pairs['is_nonadditive'].sum())}, "
            f"with official epsilon={int(pairs['I_exp_official'].notna().sum())})"
        )


if __name__ == "__main__":
    main()
