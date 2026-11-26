#!/usr/bin/env python3
"""Build the corrected Kircher single-variant labels + splits pair.

Read-only against the canonical snapshot and the curated ground-truth table; writes only under
qc/label_corrections/. Does NOT touch the frozen v1.0.1 snapshot or the live
labels/splits used by extraction.

Policy (2026-09-13): replace the frozen Kircher labels (built from the raw
29-source-file deposit, which duplicates SORT1/PKLR/LDLR/TERT at the genomic-coordinate level)
with this project's own curated ground-truth table, which already selects exactly one construct
per locus (SORT1, PKLR-48h, LDLR, TERT-GBM) and restricts to the 14 curated elements. group_id and
fold are recomputed from scratch on this corrected variant population using the UNMODIFIED,
canonical scripts/lib/group_folds.py (same tokens -- [variant, element_file_stem] -- and seed as
PROBING_PROTOCOL.yaml section 3), not a new grouping policy.
"""
from __future__ import annotations

import os
import json
import sys
from pathlib import Path

import pandas as pd

PKG_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = PKG_ROOT / "production" / "canonical_snapshot_v1.0.1"
CURATED_GT = Path(os.environ.get("PROJECT_ROOT", ".") + "/kircher_figure10_inputs/figure10_observed_all_variants.tsv")
OUT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(PKG_ROOT / "scripts" / "lib"))
from io_utils import atomic_tsv  # noqa: E402
from group_folds import component_ids, add_nested_folds  # noqa: E402

N_SPLITS = 5
SEED = 20260908  # PROBING_PROTOCOL.yaml section 3: splits.seed


def main() -> None:
    old_labels = pd.read_csv(SNAPSHOT / "labels/kircher_single_labels.tsv.gz", sep="\t", low_memory=False)
    gt = pd.read_csv(CURATED_GT, sep="\t", low_memory=False)

    frame = pd.DataFrame({
        "dataset": "kircher",
        "chrom": gt["chrom"],
        "pos": gt["pos"],
        "ref": gt["ref"],
        "alt": gt["alt"],
        "cell_type": gt["assay_cell_line"],
        "experimental_effect": gt["observed_log2_effect"],
        "experimental_se": pd.NA,  # source provides no SE, matches original protocol note
        "p_value": gt["observed_p_value"],
        "element_file_stem": gt["file_stem"],
        "element": gt["element"],
        "element_type": gt["element_type"],
        "target_gene": gt["target_gene"],
        "exclusion_reason": pd.NA,  # not carried by the curated table; flagged as open question
    })
    frame["variant_id"] = (
        frame["chrom"] + ":" + frame["pos"].astype(str) + ":" + frame["ref"] + ":" + frame["alt"]
    )
    frame["qc_pass"] = (
        gt["is_snv"].astype(bool)
        & frame["ref"].isin(list("ACGT"))
        & frame["alt"].isin(list("ACGT"))
        & (frame["ref"] != frame["alt"])
        & frame["experimental_effect"].notna()
        & frame["experimental_effect"].apply(lambda v: pd.notna(v) and abs(v) != float("inf"))
    )

    # -- group_id: unmodified canonical union-find over [variant, element_file_stem] tokens --
    records = [
        (vid, [vid, stem])
        for vid, stem in zip(frame["variant_id"], frame["element_file_stem"])
    ]
    group_map = component_ids(records, dataset="kircher")
    frame["group_id"] = frame["variant_id"].map(group_map)

    # -- fold: unmodified canonical balanced greedy assignment --
    fold_input = pd.DataFrame({
        "observation_id": frame["variant_id"],
        "variant_key": frame["variant_id"],
        "group_id": frame["group_id"],
    })
    with_folds = add_nested_folds(fold_input, dataset="kircher", n_splits=N_SPLITS, seed=SEED)
    frame["fold"] = with_folds.set_index("observation_id").loc[frame["variant_id"], "outer_fold"].to_numpy()

    labels_cols = ["dataset", "variant_id", "chrom", "pos", "ref", "alt", "cell_type",
                   "experimental_effect", "experimental_se", "qc_pass", "group_id", "fold",
                   "p_value", "element_file_stem", "element", "element_type", "target_gene",
                   "exclusion_reason"]
    labels_out = frame[labels_cols].copy()

    splits_out = pd.DataFrame({
        "variant_id": frame["variant_id"],
        "locus_group": frame["group_id"],
        "fold": frame["fold"],
        "has_single_variant_label": True,
    })

    labels_path = OUT_DIR / "labels" / "kircher_single_labels.corrected.tsv.gz"
    splits_path = OUT_DIR / "splits" / "kircher_probe_folds.corrected.tsv"
    atomic_tsv(labels_out, labels_path)
    atomic_tsv(splits_out, splits_path, gzip_output=False)

    # -- sanity checks --
    dup_variant_id = int(labels_out.duplicated("variant_id").sum())
    dup_variant_celltype = int(labels_out.duplicated(["variant_id", "cell_type"]).sum())
    n_groups = labels_out.group_id.nunique()
    fold_counts = labels_out.groupby("fold").size().to_dict()
    variant_multi_fold = int(labels_out.groupby("variant_id").fold.nunique().gt(1).sum())
    group_multi_fold = int(labels_out.groupby("group_id").fold.nunique().gt(1).sum())

    summary = {
        "old_frozen_rows": int(len(old_labels)),
        "old_frozen_unique_variants": int(old_labels.variant_id.nunique()),
        "old_frozen_qc_pass_rows": int(old_labels.qc_pass.sum()),
        "new_rows": int(len(labels_out)),
        "new_unique_variants": int(labels_out.variant_id.nunique()),
        "new_qc_pass_rows": int(labels_out.qc_pass.sum()),
        "new_elements": sorted(labels_out.element.unique().tolist()),
        "n_locus_groups": int(n_groups),
        "fold_row_counts": {str(k): int(v) for k, v in fold_counts.items()},
        "duplicate_variant_id_rows": dup_variant_id,
        "duplicate_variant_celltype_rows": dup_variant_celltype,
        "variants_spanning_gt1_fold": variant_multi_fold,
        "groups_spanning_gt1_fold": group_multi_fold,
        "labels_output_path": str(labels_path),
        "splits_output_path": str(splits_path),
    }
    print(json.dumps(summary, indent=2))
    with open(OUT_DIR / "kircher_correction_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
