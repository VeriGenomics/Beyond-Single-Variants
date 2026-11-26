#!/usr/bin/env python
"""Export the benchmark release: task tables (ground truth + locus groups + folds) and the
per-unit predictions of the five models under both readouts.

The tables are built with the same loaders as Table 1 / Table A3 (`32_table1.py`,
`36_table_a2.py`), so `epistasis_bench evaluate` on the exported files reproduces those
tables exactly (checked by `tests/test_reproduce_paper.py`).

Outputs (under --out):
  benchmark/{siraj,abell,kircher}_single_variant.tsv.gz   T1 units
  benchmark/{siraj,abell}_pairs.tsv.gz                    T2/T3 units (one row per pair x cell type)
  predictions/{dataset}_single_variant.tsv.gz             <model>_zero_shot, <model>_linear_probe
  predictions/{dataset}_pairs.tsv.gz                      predicted interaction contrast per row

This script only reads pipeline outputs under PROJECT_ROOT; it writes nothing else.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from common import MODEL_ORDER, PROBE_RESULTS, PROJECT, SHARE, load_pair_interactions, normalize_cell_type_column  # noqa: E402
from common_sets import (TRACK_MODELS, glm_probe_layer, load_pair_rows, load_sv_set,  # noqa: E402
                         lp_pair_scores)

SPLITS = SCRIPT_DIR.parents[1] / "linear_probing" / "splits"
LP_PRED_DIR = PROBE_RESULTS
READOUTS = {"zero_shot": "zs", "linear_probe": "lp"}


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


primary = load_script("primary_mb", "26_primary_modality_balanced_correlations.py")
fixed = load_script("fixed_tracksets", "17_fixed_tracksets_significant_only.py")
m22 = load_script("fig3", "22_combined_pairwise_scatter.py")


def vkey_from_track_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.rsplit("|", n=1).str[-1].str.replace(">", ":", regex=False)


def folds(dataset: str) -> pd.DataFrame:
    f = pd.read_csv(SPLITS / f"{dataset}_probe_folds.tsv", sep="\t")
    return f.drop_duplicates("variant_id").set_index("variant_id")[["locus_group", "fold"]]


def attach_groups(df: pd.DataFrame, dataset: str, key: str = "variant_key") -> pd.DataFrame:
    f = folds(dataset)
    out = df.join(f, on=key)
    if out[["locus_group", "fold"]].isna().any().any():
        raise ValueError(f"{dataset}: {int(out['fold'].isna().sum())} units lack a locus group / fold")
    out["fold"] = out["fold"].astype(int)
    return out


# ------------------------------------------------------------------ T1: Siraj / Abell

def single_variant(dataset: str):
    sv = load_sv_set(dataset)
    single = primary.read_single_balanced(primary.SINGLE_FILES[dataset], dataset, 500_000)
    single["variant_key"] = vkey_from_track_id(single["variant_id"])
    single = normalize_cell_type_column(single)
    if dataset == "abell":
        single["cell_type"] = "GM12878"
    keys = ["variant_key", "cell_type"]
    pred = sv[keys].copy()
    for model in MODEL_ORDER:
        if model in TRACK_MODELS:
            p = single[single["model"] == model][keys + ["primary_score"]].drop_duplicates(keys)
            m = sv[keys].merge(p, on=keys, how="left")["primary_score"]
        else:
            p = (fixed.load_nt_abell_predictions_patched() if (dataset == "abell" and model == "nt")
                 else fixed.load_sequence_only_predictions_corrected(dataset, model))
            p = p.drop_duplicates("variant_key").set_index("variant_key")["prediction"]
            m = sv["variant_key"].map(p)
        pred[f"{model}_zero_shot"] = m.to_numpy()
        lp = pd.read_csv(SHARE / "single_variant/linear_probing" / dataset / model / "prediction_unique.tsv.gz",
                         sep="\t", usecols=["layer", "variant_id", "cell_type", "y_pred"])
        if model not in TRACK_MODELS:
            lp = lp[lp["layer"] == glm_probe_layer(dataset, model)]
        lp = normalize_cell_type_column(lp).rename(columns={"variant_id": "variant_key"})
        if dataset == "abell":
            lp["cell_type"] = "GM12878"
        lp = lp[keys + ["y_pred"]].drop_duplicates(keys)
        pred[f"{model}_linear_probe"] = sv[keys].merge(lp, on=keys, how="left")["y_pred"].to_numpy()
    if pred.drop(columns=keys).isna().any().any():
        raise ValueError(f"{dataset} T1: missing predictions on the common set")
    truth = sv[keys + ["experimental_effect", "is_sig"]].rename(columns={"experimental_effect": "effect"})
    truth = attach_groups(truth, dataset)
    return truth, pred


# ------------------------------------------------------------------ T1: Kircher

def kircher():
    common = load_sv_set("kircher")  # element, variant_key, observed_log2_effect, fdr, is_sig
    gt = pd.read_csv(PROJECT / "kircher_figure10_inputs/figure10_observed_all_variants.tsv", sep="\t")
    gt["variant_key"] = vkey_from_track_id(gt["variant_id"])
    kb = primary.read_kircher_balanced()
    kb["variant_key"] = vkey_from_track_id(kb["variant_id"])
    keys = ["element", "variant_key"]
    pred = common[keys].copy()
    for m in TRACK_MODELS:
        z = kb[kb["model"] == m].drop_duplicates(keys)[keys + ["primary_score"]]
        pred[f"{m}_zero_shot"] = common[keys].merge(z, on=keys, how="left")["primary_score"].to_numpy()
    nt = pd.read_csv(PROJECT / "Kircher/kircher_nt_unique_variant_predictions.tsv", sep="\t")
    nt = nt[nt["scoring_status"].astype(str).eq("ok")].drop_duplicates("variant_hg38").set_index("variant_hg38")["nt_score"]
    ev = pd.read_csv(PROJECT / "Kircher/kircher_evo2_unique_variant_predictions.tsv", sep="\t")
    ev = ev[ev["score_status"].astype(str).eq("ok")].drop_duplicates("variant_key").set_index("variant_key")["evo2_delta_score"]
    pred["nt_zero_shot"] = common["variant_key"].map(nt).to_numpy()
    pred["evo2_zero_shot"] = common["variant_key"].map(ev).to_numpy()
    for m in MODEL_ORDER:
        files = sorted((LP_PRED_DIR / m / "predictions/single_variant/kircher").glob("probe_predictions_*.tsv.gz"))
        if m not in TRACK_MODELS:
            layer = glm_probe_layer("kircher", m)
            files = [f for f in files if f.name.endswith(f"_kircher_{layer}.tsv.gz")]
        p = pd.read_csv(files[0], sep="\t").drop_duplicates("variant_id").set_index("variant_id")["y_pred"]
        pred[f"{m}_linear_probe"] = common["variant_key"].map(p).to_numpy()
    cols = [f"{m}_{r}" for r in READOUTS for m in MODEL_ORDER]
    pred = pred[keys + cols]
    if pred[cols].isna().any().any():
        raise ValueError("Kircher: missing predictions on the common set")
    truth = common.rename(columns={"observed_log2_effect": "effect"})[keys + ["effect", "fdr", "is_sig"]]
    truth = attach_groups(truth, "kircher")
    return truth, pred


# ------------------------------------------------------------------ T2 / T3: pairs

def pairs(dataset: str):
    rows = load_pair_rows(dataset)
    zs = m22.zero_shot_pair_scores(dataset)  # canonical rows + modality-balanced I_<model>
    keys = ["variant1", "variant2", "cell_type"]
    if len(zs) != len(rows):
        raise ValueError(f"{dataset}: zero-shot rows {len(zs)} != canonical rows {len(rows)}")
    pred = zs[["pkey"] + keys].copy()
    for m in MODEL_ORDER:
        pred[f"{m}_zero_shot"] = zs[f"I_{m}"].to_numpy()
        lp = lp_pair_scores(dataset, m).drop_duplicates(["pkey", "cell_type"])
        pred[f"{m}_linear_probe"] = pred[["pkey", "cell_type"]].merge(
            lp[["pkey", "cell_type", "epsilon_pred"]], on=["pkey", "cell_type"], how="left")["epsilon_pred"].to_numpy()
    # Zero-shot T3 detection score for the track models (load_all_curves in 23_combined_epistasis_pr.py):
    # median predicted epsilon over all cell-type-matched tracks of the model (pair_summary.tsv:
    # accessibility, histone and TF ChIP-seq, CAGE/RNA where available). T2 uses the modality-balanced score.
    raw, _, _ = load_pair_interactions(dataset, siraj_truth_mode="full_activity_recode")
    raw = normalize_cell_type_column(raw)
    if dataset == "abell":
        raw["cell_type"] = "GM12878"
    raw = raw.drop_duplicates(["pair_id", "cell_type"])
    med = zs[["pair_id", "cell_type"]].merge(raw[["pair_id", "cell_type"] + [f"I_{m}" for m in TRACK_MODELS]],
                                            on=["pair_id", "cell_type"], how="left")
    for m in TRACK_MODELS:
        pred[f"{m}_zero_shot_t3"] = med[f"I_{m}"].to_numpy()
    cols = [f"{m}_{r}" for r in READOUTS for m in MODEL_ORDER] + [f"{m}_zero_shot_t3" for m in TRACK_MODELS]
    if pred[cols].isna().any().any():
        raise ValueError(f"{dataset}: missing pair predictions on the common set")

    truth = zs[keys + ["distance", "I_exp_official", "I_exp_fallback", "is_nonadditive"]].rename(
        columns={"I_exp_official": "epsilon_official", "I_exp_fallback": "epsilon_activity"})
    truth["is_nonadditive"] = truth["is_nonadditive"].astype(bool)
    # T2 target: Siraj = official epsilon on the significantly non-additive rows (143);
    # Abell = the published interaction coefficient for every pair (1,673).
    if dataset == "siraj":
        in_t2 = truth["is_nonadditive"] & truth["epsilon_official"].notna()
        truth["t2_target"] = truth["epsilon_official"].where(in_t2)
    else:
        truth["t2_target"] = truth["epsilon_activity"]
    f = folds(dataset)
    g1, g2 = truth["variant1"].map(f["locus_group"]), truth["variant2"].map(f["locus_group"])
    f1, f2 = truth["variant1"].map(f["fold"]), truth["variant2"].map(f["fold"])
    if g1.isna().any() or g2.isna().any() or (g1 != g2).any() or (f1 != f2).any():
        raise ValueError(f"{dataset}: pair variants disagree on locus group / fold")
    truth["locus_group"] = g1.to_numpy()
    truth["fold"] = f1.astype(int).to_numpy()
    return truth, pred[keys + cols]


def write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False, compression={"method": "gzip", "mtime": 0})
    print(f"wrote {path} ({len(df):,} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for ds in ["siraj", "abell"]:
        t, p = single_variant(ds)
        write(t, args.out / "benchmark" / f"{ds}_single_variant.tsv.gz")
        write(p, args.out / "predictions" / f"{ds}_single_variant.tsv.gz")
        t, p = pairs(ds)
        write(t, args.out / "benchmark" / f"{ds}_pairs.tsv.gz")
        write(p, args.out / "predictions" / f"{ds}_pairs.tsv.gz")
    t, p = kircher()
    write(t, args.out / "benchmark" / "kircher_single_variant.tsv.gz")
    write(p, args.out / "predictions" / "kircher_single_variant.tsv.gz")
    layers = {ds: {m: glm_probe_layer(ds, m) for m in ["nt", "evo2"]} for ds in ["siraj", "abell", "kircher"]}
    pd.DataFrame([{"dataset": d, "model": m, "layer": l} for d, v in layers.items() for m, l in v.items()]).to_csv(
        args.out / "predictions" / "glm_probe_layers.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
