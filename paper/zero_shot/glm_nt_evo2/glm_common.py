"""Shared sequence handling for the NT and Evo 2 zero-shot scorers.

Variants are one-based `chrom:pos:ref:alt` keys on GRCh38. Only SNVs and
SNV-SNV pairs are scored (the benchmark's primary analyses are restricted to
these); anything else is written out with an explicit skip reason, never
repaired.

Window conventions (identical for single variants and pairs):
  single variant : start0 = pos0 - window // 2   (variant at local index window // 2)
  pair           : outer = [min(pos0_1, pos0_2), max(pos0_i) + 1)
                   midpoint = (outer_start0 + outer_end0) // 2
                   start0 = midpoint - window // 2
All four pair haplotypes (00, 10, 01, 11) share the same reference window, so
they differ only at the two variant positions.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass

import pysam

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


@dataclass(frozen=True)
class Variant:
    chrom: str
    pos: int  # one-based
    ref: str
    alt: str

    @classmethod
    def parse(cls, key: str) -> "Variant":
        chrom, pos, ref, alt = key.split(":")
        return cls(chrom, int(pos), ref.upper(), alt.upper())

    @property
    def key(self) -> str:
        return f"{self.chrom}:{self.pos}:{self.ref}:{self.alt}"

    @property
    def pos0(self) -> int:
        return self.pos - 1

    @property
    def is_snv(self) -> bool:
        return len(self.ref) == 1 and len(self.alt) == 1 and self.ref in "ACGT" and self.alt in "ACGT"


class SkipVariant(Exception):
    """Raised for inputs that cannot be scored; the message is the skip reason."""


def fetch_window(fasta: pysam.FastaFile, chrom: str, start0: int, window: int) -> str:
    if start0 < 0:
        raise SkipVariant(f"window_before_chrom_start:{start0}")
    seq = fasta.fetch(chrom, start0, start0 + window).upper()
    if len(seq) != window:
        raise SkipVariant(f"window_past_chrom_end:fetched_{len(seq)}")
    return seq


def substitute(seq: str, offset: int, base: str) -> str:
    return seq[:offset] + base + seq[offset + 1:]


def single_windows(fasta: pysam.FastaFile, v: Variant, window: int) -> tuple[str, str, int, int]:
    """Return (ref_window, alt_window, start0, local_offset)."""
    if not v.is_snv:
        raise SkipVariant("not_snv")
    offset = window // 2
    start0 = v.pos0 - offset
    ref_seq = fetch_window(fasta, v.chrom, start0, window)
    if ref_seq[offset] != v.ref:
        raise SkipVariant(f"ref_mismatch_genome_has_{ref_seq[offset]}")
    return ref_seq, substitute(ref_seq, offset, v.alt), start0, offset


def pair_haplotypes(fasta: pysam.FastaFile, v1: Variant, v2: Variant, window: int,
                    phase_lock: int | None = None, anchor: str = "midpoint") -> tuple[dict[str, str], int, tuple[int, int]]:
    """Return ({'00','10','01','11'} -> sequence, start0, (offset1, offset2)).

    Haplotype label 'ab': a = allele at variant1, b = allele at variant2 (0 = REF, 1 = ALT).
    anchor='midpoint' centres the window on the pair midpoint; anchor='variant1'
    uses variant1's single-variant window. phase_lock=k (tokenized models) then
    shifts start0 down by the smallest amount that puts variant1 at offset
    (window // 2) mod k, i.e. the same k-mer phase as in the single-variant window.
    """
    if not (v1.is_snv and v2.is_snv):
        raise SkipVariant("not_snv_snv_pair")
    if v1.chrom != v2.chrom:
        raise SkipVariant("different_chromosomes")
    if v1.pos == v2.pos:
        raise SkipVariant("same_position")
    outer_start0 = min(v1.pos0, v2.pos0)
    outer_end0 = max(v1.pos0, v2.pos0) + 1
    midpoint = (outer_start0 + outer_end0) // 2
    start0 = (midpoint if anchor == "midpoint" else v1.pos0) - window // 2
    if phase_lock:
        start0 -= (window // 2 - (v1.pos0 - start0)) % phase_lock
    ref_seq = fetch_window(fasta, v1.chrom, start0, window)
    o1, o2 = v1.pos0 - start0, v2.pos0 - start0
    for v, o in ((v1, o1), (v2, o2)):
        if ref_seq[o] != v.ref:
            raise SkipVariant(f"ref_mismatch_{v.key}_genome_has_{ref_seq[o]}")
    haps = {
        "00": ref_seq,
        "10": substitute(ref_seq, o1, v1.alt),
        "01": substitute(ref_seq, o2, v2.alt),
        "11": substitute(substitute(ref_seq, o1, v1.alt), o2, v2.alt),
    }
    return haps, start0, (o1, o2)


def read_tsv(path: str) -> list[dict[str, str]]:
    opener = open
    if path.endswith(".gz"):
        import gzip

        opener = gzip.open
    with opener(path, "rt") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: str, rows: list[dict], columns: list[str]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row.get(c, "") for c in columns])


def shard(items: list, shard_index: int, n_shards: int) -> list:
    """Deterministic round-robin shard; (0, 1) returns everything."""
    return items[shard_index::n_shards]
