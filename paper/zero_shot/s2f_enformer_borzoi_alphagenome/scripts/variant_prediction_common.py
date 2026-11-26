#!/usr/bin/env python3
"""Shared helpers for the variant-effect prediction scripts."""

from __future__ import annotations

import os
import math
import re
from pathlib import Path

import pandas as pd


DEFAULT_BORZOI_TARGET_MAPPING_TSV = (
    os.environ.get("PROJECT_ROOT", ".") + "/"
    "kircher_figure10_inputs/borzoi_paper_target_mapping_reconstructed.tsv"
)

CELL_TYPE_CANONICAL_MAP = {
    "GM12878": "GM12878",
    "K562": "K562",
    "HEL": "K562",
    "HEL92": "K562",
    "HEL9217": "K562",
    "HEPG2": "HepG2",
    "HEPG-2": "HepG2",
    "HEPG_2": "HepG2",
    "HEK293": "HEK293T",
    "HEK293T": "HEK293T",
    "HCT116": "HCT116",
    "A549": "A549",
    "SKNSH": "SK-N-SH",
    "SK-N-SH": "SK-N-SH",
    "SK_N_SH": "SK-N-SH",
    "SK N SH": "SK-N-SH",
    "SKMEL": "SK-MEL",
    "SKMEL28": "SK-MEL",
    "SK-MEL": "SK-MEL",
    "SK-MEL-28": "SK-MEL",
    "KERATINOCYTE": "keratinocyte",
    "HACAT": "keratinocyte",
    "PANCREAS": "pancreas",
    "MIN6": "pancreas",
    "GLIOBLASTOMA": "glioblastoma",
    "GBM": "glioblastoma",
}

BORZOI_MAPPING_COLUMNS = {
    "dnase": "dnase_pattern",
    "h3k": "h3k_pattern",
    "rna": "rna_pattern",
}

CELL_TYPE_ALIASES = {
    "GM12878": ["gm12878"],
    "K562": ["k562", "hel", "hel 92", "hel92", "erythroleukemia"],
    "HepG2": ["hepg2", "hep g2", "hepg2-like"],
    "HEK293T": ["hek293", "hek293t", "hek 293", "hek 293t"],
    "HCT116": ["hct116", "hct-116"],
    "A549": ["a549"],
    "SK-N-SH": ["sk-n-sh", "sknsh", "sk n sh", "sk_ns_h", "sk-ns-h"],
    "SK-MEL": ["sk-mel", "sk mel", "sk-mel-28", "skmel", "melanocyte", "melanoma"],
    "keratinocyte": ["keratinocyte", "hacat"],
    "pancreas": ["pancreas", "pancreatic", "islet", "min6"],
    "glioblastoma": ["glioblastoma", "gbm", "glial", "astrocyte"],
}

SUMMARY_EFFECT_CANDIDATES = [
    "score",
    "effect",
    "delta",
    "log2_fold_change",
    "log_fold_change",
    "fold_change_log2",
    "alt_minus_ref",
    "mean_delta",
    "delta_log1p",
    "borzoi_delta_log1p",
    "enformer_delta_log1p",
    "alphagenome_effect",
    "alphagenome_pt_effect",
    "abs_diff",
]

SUMMARY_EXCLUDE_COLS = {
    "pos",
    "pos1",
    "position",
    "start",
    "end",
    "width",
    "row_idx",
    "variant_rank",
    "is_snv",
    "track_index",
    "target_index",
    "bin_start",
    "bin_end",
    "interval_start",
    "interval_end",
    "interval_width",
    "index",
    "global_track_index",
    "local_index",
}


def canonicalize_cell_type(value: str) -> str:
    key = re.sub(r"[\s_-]+", "", str(value).strip()).upper()
    return CELL_TYPE_CANONICAL_MAP.get(key, str(value).strip())


def cell_type_aliases(cell_type: str) -> list[str]:
    canonical = canonicalize_cell_type(cell_type)
    aliases = CELL_TYPE_ALIASES.get(canonical, [canonical.lower()])
    return sorted({canonical.lower(), *aliases})


def alias_in_text(alias: str, text: str) -> bool:
    """Whole-token alias match (text is already lower-cased). A plain substring test let the K562
    alias "hel" (HEL 92.1.7) match HeLa, epitHELial, endotHELial, T-HELper, ... and pulled 252-429
    non-K562 tracks into the K562 track set of every model (fixed; see
    see CHANGELOG.md)."""
    return re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", text) is not None


def read_borzoi_targets_text(targets_txt: str | Path = "", url: str | None = None) -> str:
    if targets_txt and Path(targets_txt).exists():
        return Path(targets_txt).read_text()
    if url is None:
        raise ValueError(f"targets_txt does not exist and no URL fallback was supplied: {targets_txt}")
    import requests

    return requests.get(url, timeout=60).text


def parse_borzoi_targets(text: str) -> pd.DataFrame:
    rows = []
    fallback_idx = 0
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        try:
            target_index = int(fields[0])
        except ValueError:
            if "identifier" in line.lower() and "description" in line.lower():
                continue
            target_index = fallback_idx
        fallback_idx = max(fallback_idx + 1, target_index + 1)
        rows.append({"target_index": target_index, "target_description": line})
    return pd.DataFrame(rows)


def load_borzoi_target_mapping(mapping_tsv: str | Path = DEFAULT_BORZOI_TARGET_MAPPING_TSV) -> pd.DataFrame:
    path = Path(mapping_tsv)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, sep="\t")


def select_borzoi_targets_by_mapping(
    targets_df: pd.DataFrame,
    source_table: str,
    modalities: list[str],
    mapping_tsv: str | Path = DEFAULT_BORZOI_TARGET_MAPPING_TSV,
) -> pd.DataFrame:
    mapping = load_borzoi_target_mapping(mapping_tsv)
    if mapping.empty:
        return pd.DataFrame()
    element = str(source_table)
    hit = mapping[mapping["element"] == element]
    if hit.empty:
        return pd.DataFrame()
    row = hit.iloc[0]
    masks = []
    for modality_name in modalities:
        col = BORZOI_MAPPING_COLUMNS[modality_name.lower()]
        pattern = str(row.get(col, "")).strip()
        if not pattern or pattern.lower() == "nan":
            continue
        masks.append(targets_df["target_description"].str.contains(pattern, regex=True, na=False))
    if not masks:
        return pd.DataFrame()
    mask = masks[0].copy()
    for next_mask in masks[1:]:
        mask = mask | next_mask
    out = targets_df.loc[mask].copy()
    out["mapping_source"] = "borzoi_paper"
    out["mapping_element"] = element
    out["mapping_modalities"] = ",".join(modalities)
    return out


def select_borzoi_targets_by_cell_type(
    targets_df: pd.DataFrame,
    cell_type: str,
    rna_only: bool = False,
) -> pd.DataFrame:
    aliases = cell_type_aliases(cell_type)
    lowered = targets_df["target_description"].str.lower()
    mask = lowered.map(lambda text: any(alias_in_text(alias, text) for alias in aliases))
    if rna_only:
        mask = mask & lowered.str.contains("rna", na=False)
    out = targets_df.loc[mask].copy()
    out["mapping_source"] = "cell_type_alias_fallback"
    out["mapping_element"] = ""
    out["mapping_modalities"] = "rna" if rna_only else "all"
    return out


def source_table_name(path: str | Path) -> str:
    name = Path(path).name
    if name.startswith("abell"):
        return "abell"
    if name.startswith("siraj"):
        return "siraj"
    stem = Path(path).stem
    return stem.replace(".hg38", "")


def row_matches_cell_type(row: pd.Series, cell_type: str, columns: list[str] | None = None) -> bool:
    aliases = cell_type_aliases(cell_type)
    candidate_columns = columns or [
        c for c in row.index if c not in {"source_table", "cell_type"} and row.get(c) is not None
    ]
    for col in candidate_columns:
        value = row.get(col)
        if pd.isna(value):
            continue
        text = str(value).lower()
        if any(alias_in_text(alias, text) for alias in aliases):
            return True
    return False


def filter_tracks_by_cell_type(df: pd.DataFrame, cell_type: str) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    preferred_columns = [
        c
        for c in [
            "cell_type",
            "biosample_name",
            "biosample",
            "track_name",
            "target_description",
            "description",
            "assay_info",
            "experiment",
            "identifier",
            "name",
        ]
        if c in df.columns
    ]
    if not preferred_columns:
        preferred_columns = [c for c in df.columns if df[c].dtype == object]
    mask = df.apply(lambda row: row_matches_cell_type(row, cell_type, preferred_columns), axis=1)
    return df.loc[mask].copy()


def choose_effect_column(df: pd.DataFrame) -> str | None:
    for col in SUMMARY_EFFECT_CANDIDATES:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            return col
    numeric_cols = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and c.lower() not in SUMMARY_EXCLUDE_COLS
    ]
    if not numeric_cols:
        return None
    ranked = sorted(
        numeric_cols,
        key=lambda c: (float(df[c].abs().fillna(0).max()), c),
        reverse=True,
    )
    return ranked[0]


def safe_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        out = float(value)
    except Exception:  # noqa: BLE001
        return None
    if math.isfinite(out):
        return out
    return None


def summarize_long_predictions(
    df: pd.DataFrame,
    group_cols: list[str],
    track_name_cols: list[str] | None = None,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[*group_cols, "effect_col", "n_tracks", "max_abs_effect"])
    effect_col = choose_effect_column(df)
    track_name_cols = track_name_cols or [
        c
        for c in ["track_name", "target_description", "description", "target_id", "target_index"]
        if c in df.columns
    ]
    rows: list[dict[str, object]] = []
    for keys, sub in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        record = dict(zip(group_cols, keys))
        record["effect_col"] = effect_col
        record["n_tracks"] = int(len(sub))
        if effect_col is None:
            record["max_abs_effect"] = None
            rows.append(record)
            continue
        effects = pd.to_numeric(sub[effect_col], errors="coerce")
        abs_effects = effects.abs()
        if abs_effects.notna().any():
            top_idx = abs_effects.idxmax()
            record["max_abs_effect"] = safe_float(abs_effects.loc[top_idx])
            record["top_effect"] = safe_float(effects.loc[top_idx])
            for col in track_name_cols:
                if col in sub.columns:
                    record[f"top_{col}"] = sub.loc[top_idx, col]
        else:
            record["max_abs_effect"] = None
        rows.append(record)
    return pd.DataFrame(rows)
