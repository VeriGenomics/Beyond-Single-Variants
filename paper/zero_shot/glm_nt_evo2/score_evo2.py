#!/usr/bin/env python
"""Zero-shot Evo 2 (7B) scores for single variants and four-haplotype pairs.

Model: arcinstitute/evo2_7b (revision bda0089f92582d5baabf0f22d9fc85f3588f6b58),
loaded with the `evo2==0.6.0` package as Evo2('evo2_7b', local_path=<evo2_7b.pt>).

Sequence score: mean per-position log-likelihood under teacher forcing, forward
strand only, over an 8,192-bp window:
    Evo2.score_sequences(seqs, prepend_bos=False, reduce_method='mean',
                         average_reverse_complement=False)
Single variant: the variant sits at local index 4,096 (window // 2);
    evo2_delta_score = score(ALT window) - score(REF window).
Pair: the window is centred on the pair midpoint (see glm_common.py);
    S_h = score(haplotype h), h in {00, 10, 01, 11};
    predicted_epsilon = S11 - S10 - S01 + S00.

Run model inference under Slurm on a GPU node (see run_score_evo2.sbatch).
"""
from __future__ import annotations

import argparse
import os
import sys

import pysam

from glm_common import SkipVariant, Variant, pair_haplotypes, read_tsv, shard, single_windows, write_tsv

WINDOW = 8192


class Evo2Scorer:
    def __init__(self, checkpoint: str, batch_size: int):
        from evo2 import Evo2

        self.model = Evo2("evo2_7b", local_path=checkpoint) if checkpoint else Evo2("evo2_7b")
        self.batch_size = batch_size

    def score(self, seqs: list[str]) -> list[float]:
        if not seqs:
            return []
        return [float(x) for x in self.model.score_sequences(
            seqs, batch_size=self.batch_size, prepend_bos=False, reduce_method="mean",
            average_reverse_complement=False)]


def score_single(scorer: Evo2Scorer, fasta: pysam.FastaFile, rows: list[dict], variant_col: str) -> list[dict]:
    records, seqs = [], []
    for row in rows:
        v = Variant.parse(row[variant_col])
        rec = {"variant_key": v.key, "window_size": WINDOW, "score_status": "skip", "skip_reason": ""}
        try:
            ref_seq, alt_seq, start0, _ = single_windows(fasta, v, WINDOW)
        except SkipVariant as e:
            rec["skip_reason"] = str(e)
            records.append(rec)
            continue
        rec.update(sequence_start0=start0, _j=len(seqs))
        seqs += [ref_seq, alt_seq]
        records.append(rec)
    scores = scorer.score(seqs)
    for rec in records:
        j = rec.pop("_j", None)
        if j is None:
            continue
        rec.update(evo2_ref_score=scores[j], evo2_alt_score=scores[j + 1],
                   evo2_delta_score=scores[j + 1] - scores[j], score_status="ok")
    return records


def score_pairs(scorer: Evo2Scorer, fasta: pysam.FastaFile, rows: list[dict]) -> list[dict]:
    order = ("00", "10", "01", "11")
    records, seqs = [], []
    for row in rows:
        v1, v2 = Variant.parse(row["variant1"]), Variant.parse(row["variant2"])
        rec = {"variant1": v1.key, "variant2": v2.key, "window_size": WINDOW, "score_status": "skip", "skip_reason": ""}
        try:
            haps, start0, _ = pair_haplotypes(fasta, v1, v2, WINDOW)
        except SkipVariant as e:
            rec["skip_reason"] = str(e)
            records.append(rec)
            continue
        rec.update(sequence_start0=start0, _j=len(seqs))
        seqs += [haps[h] for h in order]
        records.append(rec)
    scores = scorer.score(seqs)
    for rec in records:
        j = rec.pop("_j", None)
        if j is None:
            continue
        for k, h in enumerate(order):
            rec[f"S{h}"] = scores[j + k]
        rec["delta1"] = rec["S10"] - rec["S00"]
        rec["delta2"] = rec["S01"] - rec["S00"]
        rec["delta12"] = rec["S11"] - rec["S00"]
        rec["predicted_epsilon"] = rec["S11"] - rec["S10"] - rec["S01"] + rec["S00"]
        rec["score_status"] = "ok"
    return records


SINGLE_COLUMNS = ["variant_key", "evo2_ref_score", "evo2_alt_score", "evo2_delta_score", "score_status",
                  "skip_reason", "window_size", "sequence_start0"]
PAIR_COLUMNS = ["variant1", "variant2", "S00", "S10", "S01", "S11", "delta1", "delta2", "delta12",
                "predicted_epsilon", "score_status", "skip_reason", "window_size", "sequence_start0"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["single", "pair"], required=True)
    ap.add_argument("--input", required=True, help="single: TSV with a variant-key column; pair: TSV with variant1, variant2")
    ap.add_argument("--variant-col", default="variant_key")
    ap.add_argument("--fasta", required=True, help="GRCh38 FASTA (indexed)")
    ap.add_argument("--checkpoint", default=os.environ.get("EVO2_CHECKPOINT", ""),
                    help="local evo2_7b.pt; empty = let the evo2 package download it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    args = ap.parse_args()

    rows = shard(read_tsv(args.input), args.shard_index, args.n_shards)
    fasta = pysam.FastaFile(args.fasta)
    scorer = Evo2Scorer(args.checkpoint, args.batch_size)
    if args.mode == "single":
        records, cols = score_single(scorer, fasta, rows, args.variant_col), SINGLE_COLUMNS
    else:
        records, cols = score_pairs(scorer, fasta, rows), PAIR_COLUMNS
    write_tsv(args.out, records, cols)
    n_ok = sum(r["score_status"] == "ok" for r in records)
    print(f"{n_ok}/{len(records)} scored -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
