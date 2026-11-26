"""Loaders for the canonical evaluation sets built by 00_build_common_sets.py.

Every figure/table restricts to these sets so all 5 models (and both readouts)
are compared on exactly the same variants/pairs.
"""
from __future__ import annotations

import pandas as pd

from common import TABLES

SET_DIR = TABLES / "common_sets"


def pkey(a: str, b: str) -> tuple:
    return tuple(sorted((a, b)))


def load_sv_set(dataset: str, sig_only: bool = False) -> pd.DataFrame:
    df = pd.read_csv(SET_DIR / f"{dataset}_single_variant.tsv", sep="\t")
    return df[df["is_sig"]].copy() if sig_only else df


def sv_keys(dataset: str, sig_only: bool = False) -> set:
    df = load_sv_set(dataset, sig_only)
    return set(zip(df["variant_key"], df["cell_type"]))


def load_pair_rows(dataset: str) -> pd.DataFrame:
    """Row level: (variant1, variant2, cell_type). Abell has one row per pair."""
    df = pd.read_csv(SET_DIR / f"{dataset}_pairs.tsv", sep="\t")
    df["pkey"] = [pkey(a, b) for a, b in zip(df["variant1"], df["variant2"])]
    return df


def pair_keys(dataset: str) -> set:
    """Unordered coordinate-pair keys in the set (the classification unit)."""
    return set(load_pair_rows(dataset)["pkey"])


def pair_row_keys(dataset: str) -> set:
    df = load_pair_rows(dataset)
    return set(zip(df["pkey"], df["cell_type"]))


def load_official_pairs(dataset: str) -> pd.DataFrame:
    """Continuous-interaction (T2) population: non-additive rows in the set
    with a measured epsilon (Siraj official subset; Abell's 19 positives).
    Abell's continuous figure additionally uses all set pairs (fallback
    epsilon) as background."""
    df = load_pair_rows(dataset)
    return df[df["is_nonadditive"] & df["I_exp_official"].notna()].copy()


# ---------------------------------------------------------------- probe layers / pair scores

import hashlib as _hashlib
from pathlib import Path as _Path

from common import PREDICTION_TABLES, PROBE_RESULTS, PROJECT, normalize_cell_type_column

TRACK_MODELS = ["enformer", "borzoi", "alphagenome"]
LP_SUMMARY_CSV = PROBE_RESULTS / "csv/task1_significant_only_ALL_MODELS.csv"
LP_PAIR_ROOT = PREDICTION_TABLES / "pair_haplotype/linear_probing"


def glm_probe_layer(dataset: str, model: str) -> str:
    """The single NT/Evo2 layer used for every linear-probe readout (T1-T3):
    best macro-average single-variant Spearman per dataset."""
    df = pd.read_csv(LP_SUMMARY_CSV)
    macro = df[(df["model"] == model) & (df["scope"] == "macro_average_unweighted") & (df["dataset"] == dataset)]
    return macro.loc[macro["spearman"].idxmax(), "layer"]


def _stable_pair_id(dataset, a, b):
    canonical = "||".join(sorted((a, b)))
    return f"{dataset}_pair_{_hashlib.sha256(canonical.encode()).hexdigest()[:20]}"


def lp_pair_scores(dataset: str, model: str) -> pd.DataFrame:
    """Linear-probe pair prediction joined onto the canonical pair rows
    (columns: pair_id, pkey, cell_type, epsilon_pred). Track models use the
    cell-type-specific row-level file; NT/Evo2 are cell-type agnostic
    (unique-pair file, glm_probe_layer)."""
    rows = load_pair_rows(dataset)
    if model in TRACK_MODELS:
        df = pd.read_csv(LP_PAIR_ROOT / dataset / model / "prediction_pair_row_level.tsv.gz", sep="\t")
        df = normalize_cell_type_column(df)
        if dataset == "abell":
            df["cell_type"] = "GM12878"
        df["pkey"] = [pkey(a, b) for a, b in zip(df["variant1"], df["variant2"])]
        df = df.dropna(subset=["epsilon_pred"]).drop_duplicates(["pkey", "cell_type"])
        out = rows.merge(df[["pkey", "cell_type", "epsilon_pred"]], on=["pkey", "cell_type"], how="left")
    else:
        df = pd.read_csv(LP_PAIR_ROOT / dataset / model / "prediction_pair_unique.tsv.gz", sep="\t")
        df = df[df["layer"] == glm_probe_layer(dataset, model)].dropna(subset=["epsilon_pred"])
        hmap = {_stable_pair_id(dataset, a, b): pkey(a, b) for a, b in zip(rows["variant1"], rows["variant2"])}
        df["pkey"] = df["pair_id"].map(hmap)
        df = df.dropna(subset=["pkey"]).drop_duplicates("pkey")
        out = rows.merge(df[["pkey", "epsilon_pred"]], on="pkey", how="left")
    if out["epsilon_pred"].isna().any():
        raise ValueError(f"{dataset}/{model}: {int(out['epsilon_pred'].isna().sum())} set rows lack a probe prediction")
    return out[["pair_id", "pkey", "cell_type", "epsilon_pred"]]
