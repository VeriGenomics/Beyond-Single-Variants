#!/usr/bin/env python3
"""Validate four-haplotype sequence construction on Siraj pair manifests."""

from __future__ import annotations

import os
import argparse
import hashlib
from pathlib import Path

import pandas as pd
import pysam


PROJECT_DIR = Path(os.environ.get("PROJECT_ROOT", "."))

BASE_VALUE = {"A": 1.0, "C": 2.0, "G": 3.0, "T": 4.0, "N": 0.0}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest",
        default=str(PROJECT_DIR / "siraj_pair_haplotype_predictions/inputs/siraj_pair_haplotype_manifest.test20.tsv"),
    )
    ap.add_argument("--outdir", default=str(PROJECT_DIR / "siraj_pair_haplotype_predictions/validation"))
    ap.add_argument("--hg38_fa", default=os.environ.get("REF_DIR", ".") + "/hg38.p14.fa")
    ap.add_argument("--window_bp", type=int, default=401)
    return ap.parse_args()


def fetch_window_centered(fa: pysam.FastaFile, chrom: str, center_pos1: int, length: int) -> tuple[int, str]:
    half = length // 2
    start0 = (center_pos1 - 1) - half
    end0 = start0 + length
    chrom_len = fa.get_reference_length(chrom)
    left_pad = max(0, -start0)
    right_pad = max(0, end0 - chrom_len)
    start0_clamped = max(0, start0)
    end0_clamped = min(chrom_len, end0)
    seq = fa.fetch(chrom, start0_clamped, end0_clamped).upper()
    if left_pad:
        seq = "N" * left_pad + seq
    if right_pad:
        seq = seq + "N" * right_pad
    return start0, (seq + "N" * length)[:length]


def build_haplotype(ref_seq: str, offset1: int, ref1: str, alt1: str, offset2: int, ref2: str, alt2: str, h: str) -> str:
    seq = list(ref_seq)
    if seq[offset1] != ref1:
        raise ValueError(f"offset1 ref mismatch: fasta={seq[offset1]} expected={ref1}")
    if seq[offset2] != ref2:
        raise ValueError(f"offset2 ref mismatch: fasta={seq[offset2]} expected={ref2}")
    if h[0] == "1":
        seq[offset1] = alt1
    if h[1] == "1":
        seq[offset2] = alt2
    return "".join(seq)


def hand_score(seq: str, offset1: int, offset2: int) -> float:
    x = BASE_VALUE.get(seq[offset1], 0.0)
    y = BASE_VALUE.get(seq[offset2], 0.0)
    return x + (10.0 * y) + (0.5 * x * y)


def md5(text: str) -> str:
    return hashlib.md5(text.encode("ascii")).hexdigest()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.manifest, sep="\t")
    fa = pysam.FastaFile(args.hg38_fa)

    haplo_rows = []
    validation_rows = []
    for _, row in df.iterrows():
        chrom = str(row["chrom1"])
        pos1 = int(row["pos1"])
        pos2 = int(row["pos2"])
        ref1 = str(row["ref1"]).upper()
        alt1 = str(row["alt1"]).upper()
        ref2 = str(row["ref2"]).upper()
        alt2 = str(row["alt2"]).upper()
        center = int(row["pair_center_pos1"])
        start0, ref_seq = fetch_window_centered(fa, chrom, center, args.window_bp)
        offset1 = (pos1 - 1) - start0
        offset2 = (pos2 - 1) - start0
        if not (0 <= offset1 < len(ref_seq) and 0 <= offset2 < len(ref_seq)):
            raise ValueError(f"pair outside validation window: {row['pair_id']}")
        if ref_seq[offset1] != ref1 or ref_seq[offset2] != ref2:
            raise ValueError(
                f"reference mismatch for {row['pair_id']}: "
                f"offset1 {ref_seq[offset1]} vs {ref1}; offset2 {ref_seq[offset2]} vs {ref2}"
            )

        scores = {}
        for h in ["00", "10", "01", "11"]:
            seq = build_haplotype(ref_seq, offset1, ref1, alt1, offset2, ref2, alt2, h)
            scores[h] = hand_score(seq, offset1, offset2)
            haplo_rows.append(
                {
                    "pair_id": row["pair_id"],
                    "pair_row_index": int(row["pair_row_index"]),
                    "cell_type": row["cell_type"],
                    "haplotype": h,
                    "chrom": chrom,
                    "interval_start": start0,
                    "interval_end": start0 + len(ref_seq),
                    "pair_center_pos1": center,
                    "offset1": offset1,
                    "offset2": offset2,
                    "base_at_offset1": seq[offset1],
                    "base_at_offset2": seq[offset2],
                    "expected_base1": alt1 if h[0] == "1" else ref1,
                    "expected_base2": alt2 if h[1] == "1" else ref2,
                    "sequence_md5": md5(seq),
                    "local_21bp_around_var1": seq[max(0, offset1 - 10) : min(len(seq), offset1 + 11)],
                    "local_21bp_around_var2": seq[max(0, offset2 - 10) : min(len(seq), offset2 + 11)],
                    "hand_score": scores[h],
                }
            )
        delta1 = scores["10"] - scores["00"]
        delta2 = scores["01"] - scores["00"]
        delta12 = scores["11"] - scores["00"]
        epsilon = scores["11"] - scores["10"] - scores["01"] + scores["00"]

        x0 = BASE_VALUE[ref1]
        x1 = BASE_VALUE[alt1]
        y0 = BASE_VALUE[ref2]
        y1 = BASE_VALUE[alt2]
        hand_epsilon = 0.5 * (x1 - x0) * (y1 - y0)
        validation_rows.append(
            {
                "pair_id": row["pair_id"],
                "pair_row_index": int(row["pair_row_index"]),
                "cell_type": row["cell_type"],
                "chrom": chrom,
                "pos1": pos1,
                "ref1": ref1,
                "alt1": alt1,
                "pos2": pos2,
                "ref2": ref2,
                "alt2": alt2,
                "offset1": offset1,
                "offset2": offset2,
                "S00": scores["00"],
                "S10": scores["10"],
                "S01": scores["01"],
                "S11": scores["11"],
                "delta1": delta1,
                "delta2": delta2,
                "delta12": delta12,
                "epsilon_formula": epsilon,
                "epsilon_hand_closed_form": hand_epsilon,
                "epsilon_abs_diff": abs(epsilon - hand_epsilon),
                "observed_epsilon_from_activity": row.get("observed_epsilon_from_activity"),
                "siraj_mpra_epsilon": row.get("mpra_epsilon"),
            }
        )

    haplo_df = pd.DataFrame(haplo_rows)
    validation_df = pd.DataFrame(validation_rows)
    haplo_df.to_csv(outdir / "test20_haplotype_sequences.tsv.gz", sep="\t", index=False, compression="gzip")
    validation_df.to_csv(outdir / "test20_hand_scoring_validation.tsv", sep="\t", index=False)
    max_diff = validation_df["epsilon_abs_diff"].max()
    print(f"wrote_haplotypes={outdir / 'test20_haplotype_sequences.tsv.gz'}")
    print(f"wrote_validation={outdir / 'test20_hand_scoring_validation.tsv'}")
    print(f"n_pairs={len(validation_df)} max_epsilon_abs_diff={max_diff:.6g}")
    if max_diff > 1e-9:
        raise SystemExit("hand validation failed")


if __name__ == "__main__":
    main()
