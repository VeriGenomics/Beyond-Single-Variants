#!/usr/bin/env python3
"""Smoke-validate pair_common.py against real Abell/Siraj pairs before any GPU extraction.
Read-only, CPU-only, a handful of rows -- safe to run directly, not a Slurm job."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pyfaidx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair_common as pc  # noqa: E402

FASTA_PATH = os.environ.get("REF_DIR", ".") + "/hg38.p14.fa"


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return ok


def main():
    fasta = pyfaidx.Fasta(FASTA_PATH)
    all_ok = True

    for dataset in ("abell", "siraj"):
        print(f"=== {dataset} ===")
        pairs = pc.load_pair_ground_truth(dataset)
        all_ok &= check(f"{dataset}: loaded pairs", len(pairs) > 0, f"{len(pairs)} rows")

        n_before_snv = len(pairs)
        pairs = pc.filter_snv_pairs(pairs)
        print(f"  [info] {dataset}: {len(pairs)}/{n_before_snv} pairs are both-SNV")

        pairs = pc.attach_group_fold(pairs, dataset)
        avail = pairs["group_fold_available"].mean()
        all_ok &= check(f"{dataset}: group/fold resolved for both members", avail > 0.95,
                         f"{avail:.1%} available")
        mismatched = (pairs["group_id_1"].notna() & pairs["group_id_2"].notna()
                      & (pairs["group_id_1"] != pairs["group_id_2"])).sum()
        all_ok &= check(f"{dataset}: no pair spans two different groups", mismatched == 0,
                         f"{mismatched} mismatches")

        sample = pairs[pairs["group_fold_available"]].head(5)
        for _, row in sample.iterrows():
            length = 4096  # small test window, not the real model WINDOW_LEN
            result = pc.build_haplotypes(fasta, row, length)
            if result is None:
                all_ok &= check(f"{dataset} pair {row['pair_id']}: haplotypes built", False, "returned None")
                continue
            seqs = result["sequences"]
            all_ok &= check(f"{dataset} pair {row['pair_id']}: 4 haplotypes present",
                             set(seqs) == {"00", "10", "01", "11"}, str(sorted(seqs)))
            lens = {len(s) for s in seqs.values()}
            all_ok &= check(f"{dataset} pair {row['pair_id']}: all haplotypes same length",
                             lens == {length}, str(lens))
            diffs_00_10 = sum(a != b for a, b in zip(seqs["00"], seqs["10"]))
            diffs_00_01 = sum(a != b for a, b in zip(seqs["00"], seqs["01"]))
            diffs_00_11 = sum(a != b for a, b in zip(seqs["00"], seqs["11"]))
            all_ok &= check(f"{dataset} pair {row['pair_id']}: 00->10 differs at exactly 1 base",
                             diffs_00_10 == 1, str(diffs_00_10))
            all_ok &= check(f"{dataset} pair {row['pair_id']}: 00->01 differs at exactly 1 base",
                             diffs_00_01 == 1, str(diffs_00_01))
            all_ok &= check(f"{dataset} pair {row['pair_id']}: 00->11 differs at exactly 2 bases",
                             diffs_00_11 == 2, str(diffs_00_11))

            span = pc.pair_oligo_bin_span(result["left0_local"], result["right0_local"], bin_size=1)
            all_ok &= check(f"{dataset} pair {row['pair_id']}: pooling span covers both variants",
                             span["bin_lo"] <= result["left0_local"] and span["bin_hi"] >= result["right0_local"],
                             f"span=[{span['bin_lo']},{span['bin_hi']}] variants=[{result['left0_local']},{result['right0_local']}]")
        print()

    print("ALL PASS" if all_ok else "SOME FAILED")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
