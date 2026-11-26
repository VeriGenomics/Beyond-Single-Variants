#!/usr/bin/env python3
"""Build a corrected, self-contained working root for Abell/Kircher: filters the ALREADY-EXTRACTED
embedding metadata to match the corrected labels, reusing the existing embedding arrays unchanged
(no re-extraction, no GPU). Read-only against the frozen v1.0.1 snapshot and the merged
embeddings/; writes only under qc/label_corrections/corrected_root/.

Why this is needed in addition to the corrected labels files: merge_shards.py has no dependency on
labels/qc_pass at all, so the merged single_variant_metadata.tsv.gz for Abell/Kircher still reflects
the OLD (duplicate-containing) label population, baked in at extraction time. Swapping only the
labels/splits file would leave validate_embedding_format.py's uniqueness check failing exactly as
before. This script performs the metadata-side half of the fix.

Safe because: every duplicate group (Abell's pools, Kircher's alternate constructs) was verified to
have IDENTICAL sequence input (qc/{abell,kircher}_duplicate_summary.json:
all_duplicate_groups_have_identical_sequence_input == True for both), and the pooling window is
purely position-based -- so the embedding vector does not depend on which duplicate row produced
it. No embedding is recomputed; only metadata rows are filtered/relabeled, and embedding_file/
embedding_row pointers are carried through unchanged (arrays are referenced via symlink, not
copied).

Abell:  drop every metadata row whose (variant_id, cell_type_if_relevant) belongs to a duplicated
        group entirely (matches the labels correction: qc_pass -> False for the whole group, not a
        pick-one).
Kircher: inner-join metadata to the corrected labels on (variant_id, cell_type_if_relevant ==
        cell_type). This lands on exactly the curated construct's row for the four multi-construct
        loci (its cell_type is a real cell-line name, unlike the dropped siblings' "unspecified"),
        and naturally restricts to the 14 curated elements. group_id/fold/experimental_effect/
        qc_pass are then overwritten from the corrected labels (they changed completely -- new
        grouping, new folds); embedding_file/embedding_row/ref/alt/variant_id are carried through
        from the existing metadata untouched.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

PKG_ROOT = Path(__file__).resolve().parents[2]
CORR_DIR = Path(__file__).resolve().parent
CORRECTED_ROOT = CORR_DIR / "corrected_root"
MODELS = ["alphagenome", "enformer", "borzoi"]

sys.path.insert(0, str(PKG_ROOT / "scripts" / "lib"))
from io_utils import atomic_tsv  # noqa: E402

SINGLE_COLUMNS = [
    "variant_id", "cell_type_if_relevant", "group_id", "fold", "ref", "alt",
    "experimental_effect", "qc_pass", "embedding_file", "embedding_row",
]


def symlink_arrays(src_dir: Path, dst_dir: Path, referenced_files: pd.Series) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in sorted(set(referenced_files.astype(str))):
        src = src_dir / name
        dst = dst_dir / name
        if dst.exists() or dst.is_symlink():
            continue
        os.symlink(src.resolve(), dst)


def correct_abell(model: str) -> dict:
    src_dir = PKG_ROOT / f"embeddings/{model}/abell"
    meta = pd.read_csv(src_dir / "single_variant_metadata.tsv.gz", sep="\t", low_memory=False)
    dup_mask = meta.duplicated(["variant_id", "cell_type_if_relevant"], keep=False)
    corrected = meta.loc[~dup_mask].copy()

    dst_dir = CORRECTED_ROOT / f"embeddings/{model}/abell"
    dst_dir.mkdir(parents=True, exist_ok=True)
    atomic_tsv(corrected[SINGLE_COLUMNS], dst_dir / "single_variant_metadata.tsv.gz")
    symlink_arrays(src_dir, dst_dir, corrected["embedding_file"])

    remaining_dup = int(corrected.duplicated(["variant_id", "cell_type_if_relevant"]).sum())
    return {
        "model": model, "dataset": "abell",
        "input_rows": int(len(meta)), "dropped_rows": int(dup_mask.sum()),
        "output_rows": int(len(corrected)), "remaining_duplicates": remaining_dup,
    }


def correct_kircher(model: str, corrected_labels: pd.DataFrame) -> dict:
    src_dir = PKG_ROOT / f"embeddings/{model}/kircher"
    meta = pd.read_csv(src_dir / "single_variant_metadata.tsv.gz", sep="\t", low_memory=False)

    lab = corrected_labels[["variant_id", "cell_type", "group_id", "fold", "experimental_effect", "qc_pass"]].rename(
        columns={"cell_type": "cell_type_if_relevant"}
    )
    merged = meta[["variant_id", "cell_type_if_relevant", "ref", "alt", "embedding_file", "embedding_row"]].merge(
        lab, on=["variant_id", "cell_type_if_relevant"], how="inner"
    )
    corrected = merged[SINGLE_COLUMNS].copy()

    dst_dir = CORRECTED_ROOT / f"embeddings/{model}/kircher"
    dst_dir.mkdir(parents=True, exist_ok=True)
    atomic_tsv(corrected, dst_dir / "single_variant_metadata.tsv.gz")
    symlink_arrays(src_dir, dst_dir, corrected["embedding_file"])

    dup = int(corrected.duplicated(["variant_id", "cell_type_if_relevant"]).sum())
    n_expected = corrected_labels.variant_id.nunique()
    n_covered = corrected.variant_id.nunique()
    return {
        "model": model, "dataset": "kircher",
        "input_rows": int(len(meta)), "output_rows": int(len(corrected)),
        "remaining_duplicates": dup,
        "coverage": f"{n_covered}/{n_expected} ({n_covered/n_expected:.1%})",
    }


def main() -> None:
    (CORRECTED_ROOT / "labels").mkdir(parents=True, exist_ok=True)
    (CORRECTED_ROOT / "splits").mkdir(parents=True, exist_ok=True)

    # labels/splits: symlink the corrected files (label_corrections outputs) into the layout
    # validate_embedding_format.py / run_linear_probe.py expect.
    for name, src in [
        ("labels/abell_single_labels.tsv.gz", CORR_DIR / "labels/abell_single_labels.corrected.tsv.gz"),
        ("labels/kircher_single_labels.tsv.gz", CORR_DIR / "labels/kircher_single_labels.corrected.tsv.gz"),
        ("splits/abell_probe_folds.tsv", PKG_ROOT / "production/canonical_snapshot_v1.0.1/splits/abell_probe_folds.tsv"),
        ("splits/kircher_probe_folds.tsv", CORR_DIR / "splits/kircher_probe_folds.corrected.tsv"),
    ]:
        dst = CORRECTED_ROOT / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(src.resolve(), dst)

    kircher_labels = pd.read_csv(CORR_DIR / "labels/kircher_single_labels.corrected.tsv.gz", sep="\t", low_memory=False)

    results = []
    for model in MODELS:
        results.append(correct_abell(model))
        results.append(correct_kircher(model, kircher_labels))

    print(json.dumps(results, indent=2))
    with open(CORR_DIR / "metadata_correction_summary.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
