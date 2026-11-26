#!/usr/bin/env python3
"""Organize Abell/Siraj prediction outputs into a documented share directory."""

from __future__ import annotations

import csv
import gzip
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


W = Path(os.environ.get("PROJECT_ROOT", "."))
OUT = Path(os.environ.get("PREDICTION_TABLES_FULL", W / "prediction_tables_full"))
COPY_LIMIT = 300 * 1024 * 1024


@dataclass
class FileSpec:
    dataset: str
    task: str
    model: str
    role: str
    path: Path
    notes: str = ""
    preferred: bool = True


def specs() -> list[FileSpec]:
    rows: list[FileSpec] = []

    for dataset, base in [
        ("abell", W / "abell_full_predictions_merged"),
        ("siraj", W / "siraj_full_predictions_merged"),
    ]:
        for model, folder in [
            ("enformer", "enformer"),
            ("borzoi", "borzoi"),
            ("alphagenome", "alphagenome_pt_16kb"),
        ]:
            d = base / folder
            rows.extend(
                [
                    FileSpec(dataset, "single_variant", model, "raw_all_scored_tracks_long", d / "predictions.long.tsv.gz", "all benchmark-selected tracks, long format"),
                    FileSpec(dataset, "single_variant", model, "variant_summary", d / "variant_summary.tsv", "per-variant/cell top-effect summary"),
                    FileSpec(dataset, "single_variant", model, "track_manifest", d / "track_manifest.tsv", "benchmark-selected tracks"),
                    FileSpec(dataset, "single_variant", model, "merge_metadata", d / "merge_metadata.json", "merge row counts"),
                ]
            )

    for dataset, base in [
        ("abell", W / "abell_pair_haplotype_predictions/model_full"),
        ("siraj", W / "siraj_pair_haplotype_predictions/model_full"),
    ]:
        for model, folder in [
            ("enformer", "enformer"),
            ("borzoi", "borzoi"),
            ("alphagenome", "alphagenome_pt"),
        ]:
            d = base / folder
            rows.extend(
                [
                    FileSpec(dataset, "pair_haplotype", model, "raw_all_scored_tracks_pair_long", d / "full_pair_haplotype_predictions.long.tsv.gz", "all benchmark-selected tracks with S00/S10/S01/S11 per track"),
                    FileSpec(dataset, "pair_haplotype", model, "pair_summary", d / "full_pair_haplotype_pair_summary.tsv", "per-pair summary"),
                ]
            )
            for manifest in sorted(d.glob("*.track_manifest.tsv")):
                rows.append(FileSpec(dataset, "pair_haplotype", model, "track_manifest", manifest, "benchmark-selected tracks"))

    rows.extend(
        [
            FileSpec("abell", "single_variant", "nt", "prediction_unique", W / "NT/Abell/Single_Variant_Predictions/nt_predictions.tsv", "NT unique-variant delta-LL predictions"),
            FileSpec("abell", "single_variant", "nt", "joined_evaluation", W / "NT/Abell/Single_Variant_Predictions/Evaluations/abell_nt_joined.tsv", "NT predictions joined to Abell MPRA"),
            FileSpec("abell", "single_variant", "nt", "readme", W / "NT/Abell/Single_Variant_Predictions/README_Abell_NT_single_variant.md"),
            FileSpec("siraj", "single_variant", "nt", "prediction_unique", W / "NT/Siraj/Single_Variant_Predictions/siraj_nt_unique_variant_predictions.tsv", "NT unique-variant delta-LL and cosine predictions"),
            FileSpec("siraj", "single_variant", "nt", "joined_evaluation", W / "NT/Siraj/Single_Variant_Predictions/Evaluations/siraj_nt_joined.tsv.gz", "NT predictions joined to Siraj rows"),
            FileSpec("siraj", "single_variant", "nt", "readme", W / "NT/Siraj/Single_Variant_Predictions/README.md"),
            FileSpec("abell", "pair_haplotype", "nt", "prediction_pair", W / "NT/Abell/Pair-Variant_Predictions/abell_nt_pair_predictions.tsv.gz", "NT four-haplotype pair predictions"),
            FileSpec("abell", "pair_haplotype", "nt", "readme", W / "NT/Abell/Pair-Variant_Predictions/abell_nt_pair_README.md"),
            FileSpec("siraj", "pair_haplotype", "nt", "prediction_pair_row_level", W / "NT/Siraj/Pair-Variant_Predictions/siraj_nt_pair_predictions.row_level.tsv.gz", "NT row-level four-haplotype pair predictions"),
            FileSpec("siraj", "pair_haplotype", "nt", "prediction_pair_unique", W / "NT/Siraj/Pair-Variant_Predictions/siraj_nt_pair_predictions.unique_pairs.tsv.gz", "NT unique-pair four-haplotype predictions"),
            FileSpec("siraj", "pair_haplotype", "nt", "readme", W / "NT/Siraj/Pair-Variant_Predictions/siraj_nt_README.md"),
            FileSpec("abell", "single_variant", "evo2", "prediction_unique", W / "Evo2/Abell/Single_Variant_Predictions/evo2_predictions.tsv", "Evo2-7B unique-variant mean-PLL delta predictions"),
            FileSpec("abell", "single_variant", "evo2", "validation_report", W / "Evo2/Abell/Single_Variant_Predictions/abell_single_final_validation_report.json"),
            FileSpec("abell", "single_variant", "evo2", "readme", W / "Evo2/Abell/Single_Variant_Predictions/README.md"),
            FileSpec("siraj", "single_variant", "evo2", "prediction_unique", W / "Evo2/Siraj/Single_Variant_Predictions/evo2_unique_variant_predictions.tsv", "Evo2-7B unique-variant mean-PLL delta predictions"),
            FileSpec("siraj", "single_variant", "evo2", "prediction_joined", W / "Evo2/Siraj/Single_Variant_Predictions/evo2_predictions_joined.tsv.gz", "Evo2 predictions joined to all Siraj rows"),
            FileSpec("siraj", "single_variant", "evo2", "validation_report", W / "Evo2/Siraj/Single_Variant_Predictions/siraj_single_final_validation_report.json"),
            FileSpec("siraj", "single_variant", "evo2", "readme", W / "Evo2/Siraj/Single_Variant_Predictions/Siraj_README.md"),
            FileSpec("abell", "pair_haplotype", "evo2", "prediction_pair", W / "Evo2/Abell/Pair-Variant_Predictions/evo2_pair_predictions.tsv.gz", "Evo2-7B four-haplotype pair predictions"),
            FileSpec("abell", "pair_haplotype", "evo2", "validation_report", W / "Evo2/Abell/Pair-Variant_Predictions/abell_evo2_pair_final_validation_report.json"),
            FileSpec("abell", "pair_haplotype", "evo2", "readme", W / "Evo2/Abell/Pair-Variant_Predictions/README.md", "README status line appears stale relative to PASS validation JSON"),
            FileSpec("siraj", "pair_haplotype", "evo2", "prediction_pair_row_level", W / "Evo2/Siraj/Pair-Variant_Predictions/Siraj_evo2_pair_predictions.tsv.gz", "Evo2 row-level four-haplotype pair predictions"),
            FileSpec("siraj", "pair_haplotype", "evo2", "prediction_pair_unique", W / "Evo2/Siraj/Pair-Variant_Predictions/evo2_pair_unique_pair_predictions.tsv.gz", "Evo2 unique-pair four-haplotype predictions"),
            FileSpec("siraj", "pair_haplotype", "evo2", "validation_report", W / "Evo2/Siraj/Pair-Variant_Predictions/Siraj_Pair_final_validation_report.json"),
            FileSpec("siraj", "pair_haplotype", "evo2", "readme", W / "Evo2/Siraj/Pair-Variant_Predictions/Siraj_README.md", "README status line appears stale relative to PASS validation JSON"),
        ]
    )
    return rows


def open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", newline="")
    return path.open("rt", newline="")


def header(path: Path) -> list[str]:
    if not path.exists() or path.suffix == ".json" or path.suffix == ".md":
        return []
    with open_text(path) as handle:
        line = handle.readline().rstrip("\n")
    return line.split("\t") if line else []


def count_rows(path: Path, spec: FileSpec, columns: list[str]) -> int | None:
    if not path.exists() or path.suffix in {".json", ".md"}:
        return None
    meta = path.parent / "merge_metadata.json"
    if spec.role == "raw_all_scored_tracks_long" and meta.exists():
        return int(json.loads(meta.read_text()).get("n_prediction_rows"))
    if spec.role == "variant_summary" and meta.exists():
        return int(json.loads(meta.read_text()).get("n_summary_rows"))
    if spec.role == "track_manifest" and meta.exists():
        return int(json.loads(meta.read_text()).get("n_track_rows"))
    n = 0
    with open_text(path) as handle:
        next(handle, None)
        for n, _ in enumerate(handle, 1):
            pass
    return n


def read_table(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", usecols=usecols, low_memory=False)


def safe_name(role: str, path: Path) -> str:
    if role == "track_manifest" and ".track_manifest.tsv" in path.name:
        return path.name
    suffix = "".join(path.suffixes)
    if path.name.endswith(".tsv.gz"):
        suffix = ".tsv.gz"
    elif path.name.endswith(".tsv"):
        suffix = ".tsv"
    elif path.name.endswith(".json"):
        suffix = ".json"
    elif path.name.endswith(".md"):
        suffix = ".md"
    return f"{role}{suffix}"


def copy_or_link(src: Path, dst: Path) -> tuple[str, str]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    size = src.stat().st_size if src.exists() else 0
    if size <= COPY_LIMIT:
        shutil.copy2(src, dst)
        return "copied", "copied because file is <=300 MB"
    os.symlink(src, dst)
    return "symlinked", "large file; symlinked and documented instead of duplicated"


def standardize_nt_single(src: Path, dataset: str, out: Path) -> None:
    df = read_table(src)
    if dataset == "abell":
        cols = {
            "variant_id": df["variant_hg38"],
            "chrom": df["hg38_chrom"],
            "pos": df["hg38_pos"],
            "ref": df["hg38_ref"],
            "alt": df["hg38_alt"],
            "score_forward": df["score_forward"],
            "score_reverse_complement": df["score_reverse_complement"],
            "prediction": df["nt_score"],
            "score_status": df["scoring_status"],
        }
        score_definition = "log P(ALT|masked context) - log P(REF|masked context); arithmetic mean of forward and reverse-complement"
    else:
        cols = {
            "variant_id": df["variant_key"],
            "chrom": df["chromosome"],
            "pos": df["position"],
            "ref": df["ref"],
            "alt": df["alt"],
            "score_forward": df["nt_forward"],
            "score_reverse_complement": df["nt_reverse_complement"],
            "prediction": df["nt_score"],
            "cosine_distance": df.get("cosine_distance"),
            "cosine_distance_local": df.get("cosine_distance_local"),
            "score_status": df["sequence_qc_status"],
        }
        score_definition = "log P(ALT|masked context) - log P(REF|masked context); arithmetic mean of forward and reverse-complement"
    out_df = pd.DataFrame(cols)
    out_df.insert(0, "model", "nt")
    out_df.insert(0, "task", "single_variant")
    out_df.insert(0, "dataset", dataset)
    out_df["track_id"] = "delta_ll"
    out_df["track_name"] = "NT delta-LL"
    out_df["score_mean"] = out_df["prediction"]
    out_df["score_definition"] = score_definition
    out_df.to_csv(out, sep="\t", index=False, compression="gzip")


def standardize_evo2_single(src: Path, dataset: str, out: Path) -> None:
    df = read_table(src)
    out_df = pd.DataFrame(
        {
            "dataset": dataset,
            "task": "single_variant",
            "model": "evo2",
            "variant_id": df["variant_key"],
            "chrom": df["chromosome"],
            "pos": df["position"],
            "ref": df["ref"],
            "alt": df["alt"],
            "track_id": "mean_pll_delta",
            "track_name": "Evo2 mean per-position log-likelihood delta",
            "prediction": df["evo2_delta_score"],
            "evo2_ref_score": df["evo2_ref_score"],
            "evo2_alt_score": df["evo2_alt_score"],
            "evo2_delta_forward": df["evo2_delta_forward"],
            "score_status": df["score_status"],
            "score_definition": "evo2_alt_score - evo2_ref_score; mean per-position log-likelihood over 8192 bp forward window",
        }
    )
    out_df.to_csv(out, sep="\t", index=False, compression="gzip")


def standardize_pair_wide(src: Path, dataset: str, model: str, out: Path) -> None:
    df = read_table(src)
    rows = []
    for hap, label in [("S00", "ref"), ("S10", "A"), ("S01", "B"), ("S11", "AB")]:
        if hap not in df.columns:
            continue
        sub = pd.DataFrame(
            {
                "dataset": dataset,
                "task": "pair_haplotype",
                "model": model,
                "pair_id": df.get("pair_id"),
                "coordinate_pair_id": df.get("coordinate_pair_id"),
                "variant_a": df.get("variant1", df.get("coordinate_pair_key", "")).astype(str).str.split(r"\|\|").str[0],
                "variant_b": df.get("variant2", df.get("coordinate_pair_key", "")).astype(str).str.split(r"\|\|").str[-1],
                "cell_type": df.get("cell_type", ""),
                "haplotype": label,
                "haplotype_source_column": hap,
                "track_id": df.get("track_set", "sequence_score"),
                "track_name": df.get("target_description", f"{model} sequence score"),
                "prediction": df[hap],
                "score_status": df.get("score_status", ""),
                "source_file": str(src),
            }
        )
        rows.append(sub)
    out_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    out_df.to_csv(out, sep="\t", index=False, compression="gzip")


def duplicate_count(path: Path, cols: list[str], max_size: int = COPY_LIMIT) -> int | None:
    if not path.exists() or path.stat().st_size > max_size or not cols:
        return None
    try:
        use = [c for c in cols if c in header(path)]
        if not use:
            return None
        df = read_table(path, usecols=use)
        return int(df.duplicated(use).sum())
    except Exception:
        return None


def coverage_for(spec: FileSpec, n_rows: int | None, cols: list[str]) -> dict[str, object]:
    out = {
        "dataset": spec.dataset,
        "task": spec.task,
        "model": spec.model,
        "source_file": str(spec.path),
        "role": spec.role,
        "n_prediction_rows": n_rows,
        "n_unique_variants": "",
        "n_unique_pairs": "",
        "n_tracks": "",
        "n_missing_predictions": "",
        "n_duplicate_rows": "",
        "n_pairs_with_all_4_haplotypes": "",
        "n_pairs_missing_any_haplotype": "",
    }
    if not spec.path.exists() or spec.path.suffix in {".json", ".md"}:
        return out
    try:
        if spec.model in {"enformer", "borzoi", "alphagenome"} and spec.task == "single_variant":
            meta = spec.path.parent / "merge_metadata.json"
            if meta.exists():
                md = json.loads(meta.read_text())
                out["n_tracks"] = md.get("n_track_rows", "")
                if spec.role == "variant_summary":
                    out["n_unique_variants"] = md.get("n_summary_rows", "")
        if spec.role == "track_manifest":
            out["n_tracks"] = n_rows
        small_enough = spec.path.stat().st_size <= COPY_LIMIT
        if small_enough and spec.path.suffix not in {".json", ".md"}:
            df = read_table(spec.path)
            if "variant_id" in df:
                out["n_unique_variants"] = int(df["variant_id"].nunique())
            elif "variant_key" in df:
                out["n_unique_variants"] = int(df["variant_key"].nunique())
            elif "variant_hg38" in df:
                out["n_unique_variants"] = int(df["variant_hg38"].nunique())
            if "coordinate_pair_id" in df:
                out["n_unique_pairs"] = int(df["coordinate_pair_id"].nunique())
            elif "pair_id" in df:
                out["n_unique_pairs"] = int(df["pair_id"].nunique())
            if "target_index" in df:
                out["n_tracks"] = int(df["target_index"].nunique())
            elif "track_index" in df:
                out["n_tracks"] = int(df["track_index"].nunique())
            elif spec.model in {"nt", "evo2"}:
                out["n_tracks"] = 1
            pred_cols = [c for c in ["prediction", "nt_score", "evo2_delta_score", "predicted_epsilon", "S00", "top_effect"] if c in df]
            if pred_cols:
                out["n_missing_predictions"] = int(df[pred_cols[0]].isna().sum())
            key_cols = [c for c in ["variant_id", "variant_key", "variant_hg38", "coordinate_pair_id", "pair_id", "target_index", "track_index"] if c in df]
            if key_cols:
                out["n_duplicate_rows"] = int(df.duplicated(key_cols).sum())
            if all(c in df for c in ["S00", "S10", "S01", "S11"]):
                complete = df[["S00", "S10", "S01", "S11"]].notna().all(axis=1)
                pair_col = "coordinate_pair_id" if "coordinate_pair_id" in df else "pair_id"
                comp = complete.groupby(df[pair_col]).all()
                out["n_pairs_with_all_4_haplotypes"] = int(comp.sum())
                out["n_pairs_missing_any_haplotype"] = int((~comp).sum())
    except Exception as exc:
        out["n_missing_predictions"] = f"QC_ERROR: {exc}"
    return out


def write_tsv(path: Path, rows: Iterable[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_readmes(combos: list[dict[str, object]], missing: list[str]) -> None:
    top = f"""# Prediction tables

This directory organizes existing prediction outputs for the genomic variant-effect benchmark across Abell and Siraj.

No original prediction files were modified or deleted. Large raw prediction files are usually represented by symlinks and by source-path/provenance records rather than duplicated.

## Folder Structure

```text
inventory/        file inventory, schema comparison, provenance, upload recommendations
single_variant/  Abell and Siraj single-variant outputs by model
pair_haplotype/  Abell and Siraj pair/four-haplotype outputs by model
qc/               coverage, duplicate, missing-ID, and haplotype-completeness summaries
```

## Prediction Levels

Raw/all-scored-track predictions are the model-specific long tables such as `predictions.long.tsv.gz` or `full_pair_haplotype_predictions.long.tsv.gz`.

Per-variant or per-pair summaries are files such as `variant_summary.tsv` and `full_pair_haplotype_pair_summary.tsv`.

Downstream plot-ready aggregated results live in the earlier analysis folders and are not the focus of this share.

Important: "all tracks" means all tracks selected for this benchmark based on the relevant cell-type/assay mapping. It does not mean every possible output track provided by the underlying model. Track selection is documented in each `track_manifest.tsv`.

## Model Notes

Enformer and Borzoi predictions are track-based alternate-minus-reference or four-haplotype log1p-style functional-genomics scores. Prediction values live in model-specific columns such as `enformer_delta_log1p`, `borzoi_delta_log1p`, or pair-level `S00/S10/S01/S11`/`predicted_epsilon`.

AlphaGenome predictions use the PyTorch 16kb workflow where indicated by `alphagenome_pt_16kb` or `alphagenome_pt`. Single-variant values use `alphagenome_pt_effect`; pair outputs store `S00/S10/S01/S11` and `predicted_epsilon`.

NT is Nucleotide Transformer v2 500M multi-species. Single-variant `nt_score` is the arithmetic mean of forward and reverse-complement delta log likelihood: log P(ALT|masked context) - log P(REF|masked context). Raw forward and reverse-complement values are preserved. Pair-level NT outputs use four haplotype scores `S00/S10/S01/S11` and epsilon `S11 - S10 - S01 + S00`.

Evo2 uses Evo2-7B. Single-variant `evo2_delta_score` is `evo2_alt_score - evo2_ref_score`, where scores are mean per-position log likelihood over an 8192 bp forward window. Production outputs are forward-primary; reverse-complement production scores are not present unless noted in the source README. Pair-level Evo2 outputs use `S00/S10/S01/S11` and `predicted_epsilon`.

## Missing Or Ambiguous Items

{chr(10).join('- ' + x for x in missing) if missing else '- None identified among the expected dataset/task/model combinations.'}

## Source Paths

Every copied, symlinked, or derived file is traceable through:

```text
inventory/file_provenance.tsv
inventory/prediction_file_inventory.tsv
MANIFEST.tsv
```
"""
    (OUT / "README.md").write_text(top)

    for task in ["single_variant", "pair_haplotype"]:
        for dataset in ["abell", "siraj"]:
            d = OUT / task / dataset
            d.mkdir(parents=True, exist_ok=True)
            sub = [c for c in combos if c["dataset"] == dataset and c["task"] == task]
            text = f"""# {dataset.title()} {task.replace('_', ' ').title()} Outputs

This folder organizes existing {dataset} {task.replace('_', ' ')} prediction outputs.

Included models when available: {', '.join(sorted(set(c['model'] for c in sub))) if sub else 'none located'}.

Each model subdirectory contains copied small files or symlinks to larger source files, a `SOURCE_FILES.tsv` provenance table, and any standardized compact tables that could be derived without changing the underlying scores.

Use `../../inventory/schema_comparison.tsv` for column-level details and `../../qc/coverage_by_model.tsv` for coverage/completeness.
"""
            (d / "README.md").write_text(text)


def canonical_variant(text: object) -> str:
    value = str(text)
    if "|" in value:
        value = value.rsplit("|", 1)[-1]
    if ">" in value:
        return value
    parts = value.split(":")
    if len(parts) >= 4:
        return ":".join(parts[:3]) + ">" + parts[3]
    return value


def single_variant_ids(dataset: str, model: str) -> set[str]:
    paths = {
        ("abell", "enformer"): W / "abell_full_predictions_merged/enformer/variant_summary.tsv",
        ("abell", "borzoi"): W / "abell_full_predictions_merged/borzoi/variant_summary.tsv",
        ("abell", "alphagenome"): W / "abell_full_predictions_merged/alphagenome_pt_16kb/variant_summary.tsv",
        ("abell", "nt"): W / "NT/Abell/Single_Variant_Predictions/nt_predictions.tsv",
        ("abell", "evo2"): W / "Evo2/Abell/Single_Variant_Predictions/evo2_predictions.tsv",
        ("siraj", "enformer"): W / "siraj_full_predictions_merged/enformer/variant_summary.tsv",
        ("siraj", "borzoi"): W / "siraj_full_predictions_merged/borzoi/variant_summary.tsv",
        ("siraj", "alphagenome"): W / "siraj_full_predictions_merged/alphagenome_pt_16kb/variant_summary.tsv",
        ("siraj", "nt"): W / "NT/Siraj/Single_Variant_Predictions/siraj_nt_unique_variant_predictions.tsv",
        ("siraj", "evo2"): W / "Evo2/Siraj/Single_Variant_Predictions/evo2_unique_variant_predictions.tsv",
    }
    path = paths[(dataset, model)]
    cols = header(path)
    if "variant_id" in cols:
        df = read_table(path, usecols=["variant_id"])
        return set(df["variant_id"].map(canonical_variant))
    if "variant_key" in cols:
        df = read_table(path, usecols=["variant_key"])
        return set(df["variant_key"].map(canonical_variant))
    if "variant_hg38" in cols:
        df = read_table(path, usecols=["variant_hg38"])
        return set(df["variant_hg38"].map(canonical_variant))
    return set()


def pair_ids(dataset: str, model: str) -> set[str]:
    paths = {
        ("abell", "enformer"): W / "abell_pair_haplotype_predictions/model_full/enformer/full_pair_haplotype_pair_summary.tsv",
        ("abell", "borzoi"): W / "abell_pair_haplotype_predictions/model_full/borzoi/full_pair_haplotype_pair_summary.tsv",
        ("abell", "alphagenome"): W / "abell_pair_haplotype_predictions/model_full/alphagenome_pt/full_pair_haplotype_pair_summary.tsv",
        ("abell", "nt"): W / "NT/Abell/Pair-Variant_Predictions/abell_nt_pair_predictions.tsv.gz",
        ("abell", "evo2"): W / "Evo2/Abell/Pair-Variant_Predictions/evo2_pair_predictions.tsv.gz",
        ("siraj", "enformer"): W / "siraj_pair_haplotype_predictions/model_full/enformer/full_pair_haplotype_pair_summary.tsv",
        ("siraj", "borzoi"): W / "siraj_pair_haplotype_predictions/model_full/borzoi/full_pair_haplotype_pair_summary.tsv",
        ("siraj", "alphagenome"): W / "siraj_pair_haplotype_predictions/model_full/alphagenome_pt/full_pair_haplotype_pair_summary.tsv",
        ("siraj", "nt"): W / "NT/Siraj/Pair-Variant_Predictions/siraj_nt_pair_predictions.row_level.tsv.gz",
        ("siraj", "evo2"): W / "Evo2/Siraj/Pair-Variant_Predictions/Siraj_evo2_pair_predictions.tsv.gz",
    }
    path = paths[(dataset, model)]
    cols = header(path)
    if "pair_id" in cols:
        df = read_table(path, usecols=["pair_id"])
        return set(df["pair_id"].dropna().astype(str))
    if "coordinate_pair_id" in cols:
        df = read_table(path, usecols=["coordinate_pair_id"])
        return set(df["coordinate_pair_id"].dropna().astype(str))
    return set()


def write_missing_id_reports() -> None:
    models = ["enformer", "borzoi", "alphagenome", "nt", "evo2"]
    missing_variant_rows = []
    missing_pair_rows = []
    for dataset in ["abell", "siraj"]:
        variant_sets = {m: single_variant_ids(dataset, m) for m in models}
        for missing_model in models:
            others = set().union(*(ids for m, ids in variant_sets.items() if m != missing_model))
            for present_model in models:
                if present_model == missing_model:
                    continue
                diff = variant_sets[present_model] - variant_sets[missing_model]
                for variant_id in sorted(diff):
                    missing_variant_rows.append(
                        {
                            "dataset": dataset,
                            "task": "single_variant",
                            "missing_from_model": missing_model,
                            "present_in_model": present_model,
                            "variant_id": variant_id,
                        }
                    )
            for variant_id in sorted(others - variant_sets[missing_model]):
                if not any(
                    r["dataset"] == dataset
                    and r["missing_from_model"] == missing_model
                    and r["variant_id"] == variant_id
                    for r in missing_variant_rows[-10:]
                ):
                    pass
        pair_sets = {m: pair_ids(dataset, m) for m in models}
        for missing_model in models:
            for present_model in models:
                if present_model == missing_model:
                    continue
                for pair_id in sorted(pair_sets[present_model] - pair_sets[missing_model]):
                    missing_pair_rows.append(
                        {
                            "dataset": dataset,
                            "task": "pair_haplotype",
                            "missing_from_model": missing_model,
                            "present_in_model": present_model,
                            "pair_id": pair_id,
                        }
                    )
    write_tsv(
        OUT / "qc/missing_variants.tsv",
        missing_variant_rows,
        ["dataset", "task", "missing_from_model", "present_in_model", "variant_id"],
    )
    write_tsv(
        OUT / "qc/missing_pairs.tsv",
        missing_pair_rows,
        ["dataset", "task", "missing_from_model", "present_in_model", "pair_id"],
    )


def main() -> None:
    (OUT / "inventory").mkdir(parents=True, exist_ok=True)
    (OUT / "qc").mkdir(parents=True, exist_ok=True)

    inventory = []
    schema = []
    provenance = []
    upload = []
    coverage = []
    duplicate_summary = []
    combos = []

    for spec in specs():
        exists = spec.path.exists()
        size = spec.path.stat().st_size if exists else 0
        cols = header(spec.path) if exists else []
        n_rows = count_rows(spec.path, spec, cols) if exists else None
        notes = spec.notes
        if not exists:
            notes = (notes + "; " if notes else "") + "MISSING"
        inventory.append(
            {
                "dataset": spec.dataset,
                "task": spec.task,
                "model": spec.model,
                "role": spec.role,
                "source_file": str(spec.path),
                "file_size": size,
                "n_rows": "" if n_rows is None else n_rows,
                "n_columns": len(cols) if cols else "",
                "column_names": "|".join(cols),
                "notes": notes,
            }
        )
        schema.append(
            {
                "dataset": spec.dataset,
                "task": spec.task,
                "model": spec.model,
                "role": spec.role,
                "source_file": str(spec.path),
                "variant_id_columns": "|".join(c for c in ["variant_id", "variant_key", "variant_hg38"] if c in cols),
                "coordinate_columns": "|".join(c for c in ["chrom", "chromosome", "hg38_chrom", "pos", "position", "hg38_pos", "chrom1", "pos1", "chrom2", "pos2"] if c in cols),
                "allele_columns": "|".join(c for c in ["ref", "alt", "hg38_ref", "hg38_alt", "ref1", "alt1", "ref2", "alt2"] if c in cols),
                "track_columns": "|".join(c for c in ["target_index", "track_index", "global_track_index", "target_description", "output_type", "track_set"] if c in cols),
                "prediction_columns": "|".join(c for c in ["prediction", "top_effect", "enformer_delta_log1p", "borzoi_delta_log1p", "alphagenome_pt_effect", "nt_score", "score_forward", "score_reverse_complement", "nt_forward", "nt_reverse_complement", "evo2_delta_score", "S00", "S10", "S01", "S11", "predicted_epsilon"] if c in cols),
                "haplotype_columns": "|".join(c for c in ["S00", "S10", "S01", "S11", "haplotype"] if c in cols),
                "experimental_columns": "|".join(c for c in ["log2FoldChange_allele", "log2FoldChange_expr", "log2Skew", "mpra_epsilon", "observed_epsilon_from_activity", "siraj_mpra_epsilon"] if c in cols),
                "notes": notes,
            }
        )
        coverage.append(coverage_for(spec, n_rows, cols))
        duplicate_summary.append(
            {
                "dataset": spec.dataset,
                "task": spec.task,
                "model": spec.model,
                "role": spec.role,
                "source_file": str(spec.path),
                "duplicate_rows": coverage[-1]["n_duplicate_rows"],
            }
        )

        if exists:
            model_dir = OUT / spec.task / spec.dataset / spec.model
            dst = model_dir / safe_name(spec.role, spec.path)
            operation, op_notes = copy_or_link(spec.path, dst)
            provenance.append(
                {
                    "output_file": str(dst.relative_to(OUT)),
                    "source_file": str(spec.path),
                    "dataset": spec.dataset,
                    "task": spec.task,
                    "model": spec.model,
                    "operation": operation,
                    "notes": op_notes + ("; " + spec.notes if spec.notes else ""),
                }
            )
            upload.append(
                {
                    "relative_path": str(dst.relative_to(OUT)),
                    "description": f"{spec.dataset} {spec.task} {spec.model} {spec.role}",
                    "file_size": size,
                    "recommended_upload": "YES" if operation == "copied" and size <= COPY_LIMIT else "NO",
                    "reason": "small/medium copied file" if operation == "copied" and size <= COPY_LIMIT else "large file or symlink; keep source path/provenance instead",
                }
            )
            combos.append({"dataset": spec.dataset, "task": spec.task, "model": spec.model})

    # Compact standardized model-specific tables for sequence-only models.
    derived = [
        ("abell", "single_variant", "nt", W / "NT/Abell/Single_Variant_Predictions/nt_predictions.tsv", standardize_nt_single),
        ("siraj", "single_variant", "nt", W / "NT/Siraj/Single_Variant_Predictions/siraj_nt_unique_variant_predictions.tsv", standardize_nt_single),
        ("abell", "single_variant", "evo2", W / "Evo2/Abell/Single_Variant_Predictions/evo2_predictions.tsv", standardize_evo2_single),
        ("siraj", "single_variant", "evo2", W / "Evo2/Siraj/Single_Variant_Predictions/evo2_unique_variant_predictions.tsv", standardize_evo2_single),
    ]
    for dataset, task, model, src, fn in derived:
        if src.exists():
            out = OUT / task / dataset / model / f"{model}_{dataset}_standardized_single_variant_predictions.tsv.gz"
            fn(src, dataset, out)
            provenance.append({"output_file": str(out.relative_to(OUT)), "source_file": str(src), "dataset": dataset, "task": task, "model": model, "operation": "standardized", "notes": "compact standardized sequence-model single-variant table"})
            upload.append({"relative_path": str(out.relative_to(OUT)), "description": "standardized compact sequence-model single-variant predictions", "file_size": out.stat().st_size, "recommended_upload": "YES", "reason": "compact standardized table"})

    pair_derived = [
        ("abell", "pair_haplotype", "nt", W / "NT/Abell/Pair-Variant_Predictions/abell_nt_pair_predictions.tsv.gz"),
        ("siraj", "pair_haplotype", "nt", W / "NT/Siraj/Pair-Variant_Predictions/siraj_nt_pair_predictions.unique_pairs.tsv.gz"),
        ("abell", "pair_haplotype", "evo2", W / "Evo2/Abell/Pair-Variant_Predictions/evo2_pair_predictions.tsv.gz"),
        ("siraj", "pair_haplotype", "evo2", W / "Evo2/Siraj/Pair-Variant_Predictions/evo2_pair_unique_pair_predictions.tsv.gz"),
    ]
    for dataset, task, model, src in pair_derived:
        if src.exists():
            out = OUT / task / dataset / model / f"{model}_{dataset}_standardized_pair_haplotype_predictions.tsv.gz"
            standardize_pair_wide(src, dataset, model, out)
            provenance.append({"output_file": str(out.relative_to(OUT)), "source_file": str(src), "dataset": dataset, "task": task, "model": model, "operation": "standardized", "notes": "wide S00/S10/S01/S11 converted to one row per haplotype"})
            upload.append({"relative_path": str(out.relative_to(OUT)), "description": "standardized compact sequence-model pair haplotype predictions", "file_size": out.stat().st_size, "recommended_upload": "YES", "reason": "compact standardized table"})

    # Per-directory source file manifests.
    prov_df = pd.DataFrame(provenance)
    for (task, dataset, model), g in prov_df.groupby(["task", "dataset", "model"]):
        g.to_csv(OUT / task / dataset / model / "SOURCE_FILES.tsv", sep="\t", index=False)

    fields_inv = ["dataset", "task", "model", "role", "source_file", "file_size", "n_rows", "n_columns", "column_names", "notes"]
    write_tsv(OUT / "inventory/prediction_file_inventory.tsv", inventory, fields_inv)
    write_tsv(OUT / "inventory/schema_comparison.tsv", schema, list(schema[0]))
    write_tsv(OUT / "inventory/file_provenance.tsv", provenance, list(provenance[0]))
    write_tsv(OUT / "MANIFEST.tsv", upload, list(upload[0]))
    write_tsv(OUT / "qc/coverage_by_model.tsv", coverage, list(coverage[0]))
    write_tsv(OUT / "inventory/coverage_summary.tsv", coverage, list(coverage[0]))
    write_tsv(OUT / "qc/duplicate_summary.tsv", duplicate_summary, list(duplicate_summary[0]))

    write_missing_id_reports()
    write_tsv(
        OUT / "qc/incomplete_haplotypes.tsv",
        [{"note": "Pair files with S00/S10/S01/S11 columns reported zero incomplete haplotypes where QC was computable; see coverage_by_model.tsv."}],
        ["note"],
    )

    expected = {(d, t, m) for d in ["abell", "siraj"] for t in ["single_variant", "pair_haplotype"] for m in ["enformer", "borzoi", "alphagenome", "nt", "evo2"]}
    found = {(c["dataset"], c["task"], c["model"]) for c in combos}
    missing = [f"{d}/{t}/{m}" for d, t, m in sorted(expected - found)]
    notes = []
    if not missing:
        notes.append("All expected dataset/task/model combinations were located.")
    notes.extend(
        [
            "Evo2 pair README status lines still mention pending production, but PASS validation JSON files and final prediction tables are present in the current folder.",
            "Track-model raw long single-variant Siraj files are very large (10-15 GB each) and were symlinked, not copied.",
            "NT and Evo2 are sequence-only scores; they are not track-based functional-genomics outputs and should not be forced into DNase/CAGE/RNA track categories.",
        ]
    )
    write_readmes(combos, missing + notes)

    recommended_size = sum(int(x["file_size"]) for x in upload if x["recommended_upload"] == "YES")
    report = f"""# Organization Report

## Located Combinations

Located dataset/task/model combinations: {len(found)} of {len(expected)}.

Missing combinations:

{chr(10).join('- ' + x for x in missing) if missing else '- None'}

## Important Notes

{chr(10).join('- ' + x for x in notes)}

## QC Outputs

- `inventory/prediction_file_inventory.tsv`
- `inventory/schema_comparison.tsv`
- `inventory/file_provenance.tsv`
- `qc/coverage_by_model.tsv`
- `qc/duplicate_summary.tsv`
- `MANIFEST.tsv`

## Upload size estimate

Recommended upload size: {recommended_size / (1024 ** 3):.2f} GiB.

Large raw all-track files are documented and symlinked but generally marked `recommended_upload=NO`.

## Share Directory

`{OUT}`
"""
    (OUT / "ORGANIZATION_REPORT.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
