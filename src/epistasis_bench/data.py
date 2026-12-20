"""Loading benchmark task tables and aligning predictions to them."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

DATASETS_SINGLE = ("siraj", "abell", "kircher")
DATASETS_PAIR = ("siraj", "abell")
MODELS = ("enformer", "borzoi", "alphagenome", "nt", "evo2")
TRACK_MODELS = ("enformer", "borzoi", "alphagenome")
READOUTS = ("zero_shot", "linear_probe")


def repo_root() -> Path:
    """The repository checkout: the source tree for an editable install, else the current directory."""
    src_checkout = Path(__file__).resolve().parents[2]
    if (src_checkout / "data" / "benchmark").is_dir():
        return src_checkout
    return Path.cwd()


def data_dir() -> Path:
    """Benchmark task tables (`data/benchmark/`), overridable with $EPISTASIS_BENCH_DATA."""
    return Path(os.environ.get("EPISTASIS_BENCH_DATA", repo_root() / "data" / "benchmark"))


def predictions_dir() -> Path:
    """Baseline predictions (`predictions/`), overridable with $EPISTASIS_BENCH_PREDICTIONS."""
    return Path(os.environ.get("EPISTASIS_BENCH_PREDICTIONS", repo_root() / "predictions"))


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        if path.name == "siraj_single_variant.tsv.gz" and path.parent == predictions_dir():
            hint = "omitted from git due to size; see predictions/README.md to regenerate"
        elif path.name.startswith("abell_") and path.parent == data_dir():
            hint = "Abell et al. values are not redistributed; run: python scripts/rebuild_abell.py"
        elif not path.parent.is_dir():
            hint = "set EPISTASIS_BENCH_DATA / EPISTASIS_BENCH_PREDICTIONS or run from the repository root"
        else:
            hint = "check EPISTASIS_BENCH_DATA / EPISTASIS_BENCH_PREDICTIONS"
        raise FileNotFoundError(f"{path} not found ({hint})")
    return pd.read_csv(path, sep="\t", low_memory=False)


def abell_available() -> bool:
    """True once scripts/rebuild_abell.py has rebuilt the Abell task tables."""
    return all((data_dir() / f"abell_{k}.tsv.gz").exists() for k in ("single_variant", "pairs"))


def load_single_variant(dataset: str) -> pd.DataFrame:
    if dataset not in DATASETS_SINGLE:
        raise ValueError(f"single-variant datasets: {DATASETS_SINGLE}")
    df = _read(data_dir() / f"{dataset}_single_variant.tsv.gz")
    df["is_sig"] = df["is_sig"].astype(bool)
    return df


def load_pairs(dataset: str) -> pd.DataFrame:
    if dataset not in DATASETS_PAIR:
        raise ValueError(f"pair datasets: {DATASETS_PAIR}")
    df = _read(data_dir() / f"{dataset}_pairs.tsv.gz")
    df["is_nonadditive"] = df["is_nonadditive"].astype(bool)
    return df


def load_baseline_predictions(dataset: str, level: str) -> pd.DataFrame:
    """level: 'single_variant' or 'pairs'. Rows are aligned 1:1 with the task table."""
    return _read(predictions_dir() / f"{dataset}_{level}.tsv.gz")


def pair_key(v1: pd.Series, v2: pd.Series) -> pd.Series:
    a, b = v1.astype(str).to_numpy(), v2.astype(str).to_numpy()
    lo, hi = np.where(a <= b, a, b), np.where(a <= b, b, a)
    return pd.Series([f"{x}|{y}" for x, y in zip(lo, hi)], index=v1.index)


def align_single_variant(task: pd.DataFrame, pred: pd.DataFrame, column: str = "prediction",
                         dataset: Optional[str] = None) -> pd.Series:
    """Map a user prediction table onto the task rows.

    Required columns: `variant_key` (chrom:pos:ref:alt, hg38) and `column`. Optional:
    `cell_type` (otherwise one prediction per variant is used for every cell type) and, for
    Kircher, `element`.
    """
    keys = ["variant_key"]
    if "cell_type" in pred.columns and "cell_type" in task.columns:
        keys.append("cell_type")
    if "element" in pred.columns and "element" in task.columns:
        keys.append("element")
    p = pred[keys + [column]].drop_duplicates()
    if p.duplicated(keys).any():
        raise ValueError(f"conflicting predictions for the same {keys}")
    return task[keys].merge(p, on=keys, how="left")[column].set_axis(task.index)


def align_pairs(task: pd.DataFrame, pred: pd.DataFrame, column: str = "prediction") -> pd.Series:
    """Map a user prediction table of interaction contrasts onto the task rows.

    Required columns: `variant1`, `variant2` (order does not matter) and `column`
    (I = S_AB - S_A - S_B + S_REF). Optional: `cell_type`.
    """
    t = task.assign(_pk=pair_key(task["variant1"], task["variant2"]))
    p = pred.assign(_pk=pair_key(pred["variant1"], pred["variant2"]))
    keys = ["_pk"] + (["cell_type"] if "cell_type" in pred.columns else [])
    p = p[keys + [column]].drop_duplicates()
    if p.duplicated(keys).any():
        raise ValueError("conflicting predictions for the same pair" + (" and cell type" if len(keys) > 1 else ""))
    return t[keys].merge(p, on=keys, how="left")[column].set_axis(task.index)
