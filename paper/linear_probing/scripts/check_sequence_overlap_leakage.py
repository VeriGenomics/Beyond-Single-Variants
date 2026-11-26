#!/usr/bin/env python3
"""Verify no two variants with overlapping designed oligos land in different folds.

This is the direct test of correction C8. The annotation-based grouping alone left most Siraj
variants as singleton components (source ``region`` covers only 25.8% of them), which meant 26,119
pairs of QC-passing variants sat within 200 bp of each other -- overlapping oligos, i.e. shared
assayed sequence -- on opposite sides of a train/test split. Leakage assertions keyed on variant or
group identity cannot see this, because the two variants are genuinely distinct variants in
genuinely distinct groups; only proximity reveals it.

Reports, per dataset and per window, the number of adjacent QC-passing variant pairs that are in
different groups and in different folds. After C8 the counts inside each dataset's own oligo span
must be zero. Windows wider than the span are expected to be non-zero and are printed as context,
not as failures -- variants 500 bp apart share no sequence and are legitimately separable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

from io_utils import atomic_json  # noqa: E402
from path_safety import PROJECT_ROOT  # noqa: E402

WINDOWS = (100, 200, 500, 1000)


def neighbour_table(labels: pd.DataFrame) -> pd.DataFrame:
    """Consecutive position-sorted pairs per chromosome.

    Checking only adjacent pairs is exact here, not an approximation of checking all pairs. For any
    two variants a < c whose gap is below the window, every consecutive gap between them is a
    non-negative part of that total and so is also below the window. Each of those adjacent pairs is
    therefore itself enforced into one group, and group membership is transitive -- so a and c end
    up in the same group and the same fold via the chain. Checking O(n) adjacent pairs is thus
    logically equivalent to checking all O(n^2) pairs within the window.
    """
    usable = (labels.loc[labels.qc_pass]
              .drop_duplicates("variant_id")
              .sort_values(["chrom", "pos"]))
    frames = []
    for _, group in usable.groupby("chrom", sort=False):
        pos = group.pos.to_numpy()
        if len(pos) < 2:
            continue
        fold = group.fold.to_numpy()
        gid = group.group_id.to_numpy()
        frames.append(pd.DataFrame({
            "gap": np.diff(pos),
            "same_group": gid[:-1] == gid[1:],
            "same_fold": fold[:-1] == fold[1:],
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["gap", "same_group", "same_fold"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--datasets", nargs="*", default=["siraj", "abell", "kircher"])
    args = parser.parse_args()
    root = Path(args.root).resolve()

    spans = json.loads((root / "qc/group_component_report.json").read_text())["datasets"]
    results, failures = [], []

    for dataset in args.datasets:
        labels = pd.read_csv(root / f"labels/{dataset}_single_labels.tsv.gz", sep="\t",
                             usecols=["variant_id", "chrom", "pos", "qc_pass", "group_id", "fold"],
                             low_memory=False)
        span = spans[dataset]["oligo_overlap"]["oligo_span_bp"]
        adj = neighbour_table(labels)
        entry = {"dataset": dataset, "oligo_span_bp": span,
                 "qc_pass_variants": int(labels.loc[labels.qc_pass].variant_id.nunique()),
                 "median_adjacent_gap_bp": float(adj.gap.median()) if len(adj) else None,
                 "windows": []}
        print(f"=== {dataset} (oligo span {span}) ===")
        for window in WINDOWS:
            mask = adj.gap < window
            n = int(mask.sum())
            diff_group = int((~adj.loc[mask, "same_group"]).sum()) if n else 0
            diff_fold = int((~adj.loc[mask, "same_fold"]).sum()) if n else 0
            # only windows at or inside the assay's own oligo span imply shared sequence
            enforced = span is not None and window <= span
            ok = (diff_fold == 0) if enforced else True
            entry["windows"].append({"window_bp": window, "neighbour_pairs": n,
                                     "different_group": diff_group, "different_fold": diff_fold,
                                     "enforced": enforced, "passed": ok})
            tag = ("ENFORCED " + ("PASS" if ok else "FAIL")) if enforced else "context"
            print(f"  <{window:>5} bp: {n:>7} pairs | diff group {diff_group:>7} | "
                  f"diff fold {diff_fold:>7}  [{tag}]")
            if not ok:
                failures.append(f"{dataset}: {diff_fold} overlapping pairs split across folds "
                                f"within {window} bp")
        results.append(entry)

    status = "PASS" if not failures else "FAIL"
    atomic_json({"status": status, "failures": failures, "results": results},
                root / "qc/sequence_overlap_leakage.json")
    print(f"\nstatus: {status}")
    if failures:
        for f in failures:
            print("  FAIL:", f)
        raise SystemExit("sequence-overlap leakage detected -- splits not fit to freeze")


if __name__ == "__main__":
    main()
