"""Validated GRCh38 single and four-haplotype construction.

Independently adapted from the read-only historical modules ``abell_nt/data.py``,
``nt_pair/data.py``, ``evo2_scoring/data.py`` and ``evo2_pair/data.py``.  The
historical files remain untouched; exact provenance is recorded in the audit.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

DNA = frozenset("ACGT")
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def reverse_complement(sequence: str) -> str:
    return sequence.translate(COMP)[::-1]


def sequence_hash(sequence: str) -> str:
    return hashlib.sha256(sequence.encode()).hexdigest()


def substitute_snv(sequence: str, index: int, ref: str, alt: str) -> str:
    ref, alt = ref.upper(), alt.upper()
    if ref not in DNA or alt not in DNA or ref == alt:
        raise ValueError("noncanonical_snv")
    if sequence[index].upper() != ref:
        raise ValueError("sequence_ref_mismatch")
    result = sequence[:index] + alt + sequence[index + 1:]
    if [i for i, (a, b) in enumerate(zip(sequence, result)) if a != b] != [index]:
        raise ValueError("single_edit_diff_assertion_failed")
    return result


def fetch_single(fasta, chrom: str, pos1: int, ref: str, length: int, *, nt_phase: int | None = None):
    if length <= 0:
        raise ValueError("invalid_context_length")
    center = length // 2
    if nt_phase is not None:
        if length % 6 or nt_phase not in range(6):
            raise ValueError("invalid_nt_phase_or_length")
        center += (nt_phase - center % 6) % 6
        if center >= length:
            center -= 6
    start0 = int(pos1) - 1 - center
    if start0 < 0:
        raise ValueError("insufficient_left_context")
    try:
        sequence = str(fasta[str(chrom)][start0:start0 + length]).upper()
    except KeyError as exc:
        raise ValueError("chromosome_not_in_fasta") from exc
    if len(sequence) != length:
        raise ValueError("insufficient_right_context")
    if sequence[center] != str(ref).upper():
        raise ValueError(f"fasta_ref_mismatch:{sequence[center]}!={str(ref).upper()}")
    return sequence, center, start0


@dataclass(frozen=True)
class Haplotype:
    name: str
    sequence: str
    allele_spans: dict[int, tuple[int, int]]
    alleles: dict[int, str]


@dataclass(frozen=True)
class PairWindow:
    chromosome: str
    start0: int
    haplotypes: dict[str, Haplotype]


def _nt_pair_start(left0: int, right0: int, length: int, phase: int) -> int:
    ideal = (left0 + right0 - length) // 2
    residue = (left0 - phase) % 6
    above = ideal + ((residue - ideal) % 6)
    valid = [x for x in (above, above - 6) if x >= 0]
    if not valid:
        raise ValueError("insufficient_left_context")
    return min(valid, key=lambda x: (abs(x - ideal), x))


def build_pair(fasta, row, length: int, *, nt_phase: int | None = None) -> PairWindow:
    edits = []
    for locus in (1, 2):
        chrom = str(row[f"chrom{locus}"])
        ref, alt = str(row[f"ref{locus}"]).upper(), str(row[f"alt{locus}"]).upper()
        if not ref or not alt or set(ref + alt) - DNA:
            raise ValueError(f"noncanonical_allele_locus{locus}")
        edits.append({"locus": locus, "chrom": chrom, "pos0": int(row[f"pos{locus}"]) - 1, "ref": ref, "alt": alt})
    if edits[0]["chrom"] != edits[1]["chrom"]:
        raise ValueError("cross_chromosome_pair")
    edits.sort(key=lambda x: (x["pos0"], x["locus"]))
    if edits[1]["pos0"] < edits[0]["pos0"] + len(edits[0]["ref"]):
        raise ValueError("overlapping_reference_alleles")
    left0 = edits[0]["pos0"]
    right0 = max(x["pos0"] + len(x["ref"]) for x in edits)
    if nt_phase is None:
        start0 = (left0 + right0) // 2 - length // 2
    else:
        start0 = _nt_pair_start(left0, right0, length, nt_phase)
    if start0 < 0:
        raise ValueError("insufficient_left_context")
    restore = sum(max(0, len(x["ref"]) - len(x["alt"])) for x in edits)
    reference = str(fasta[edits[0]["chrom"]][start0:start0 + length + restore]).upper()
    if len(reference) != length + restore:
        raise ValueError("insufficient_right_context")
    for edit in edits:
        offset = edit["pos0"] - start0
        observed = reference[offset:offset + len(edit["ref"])]
        if observed != edit["ref"]:
            raise ValueError(f"fasta_ref_mismatch_locus{edit['locus']}:{observed}!={edit['ref']}")

    haplotypes: dict[str, Haplotype] = {}
    for name, choices in {"REF": (False, False), "A": (True, False), "B": (False, True), "AB": (True, True)}.items():
        pieces, spans, alleles = [], {}, {}
        cursor = output_pos = 0
        for edit in edits:
            offset = edit["pos0"] - start0
            prefix = reference[cursor:offset]
            pieces.append(prefix); output_pos += len(prefix)
            allele = edit["alt"] if choices[edit["locus"] - 1] else edit["ref"]
            pieces.append(allele)
            spans[edit["locus"]] = (output_pos, output_pos + len(allele))
            alleles[edit["locus"]] = allele
            output_pos += len(allele)
            cursor = offset + len(edit["ref"])
        pieces.append(reference[cursor:])
        sequence = "".join(pieces)[:length]
        if len(sequence) != length or any(end > length for _, end in spans.values()):
            raise ValueError("haplotype_length_or_crop_failure")
        haplotypes[name] = Haplotype(name, sequence, spans, alleles)

    ref = haplotypes["REF"].sequence
    if ref != reference[:length]:
        raise ValueError("ref_haplotype_not_reference")
    if len({len(x.sequence) for x in haplotypes.values()}) != 1:
        raise ValueError("haplotype_length_mismatch")
    return PairWindow(edits[0]["chrom"], start0, haplotypes)


def reverse_haplotype(haplotype: Haplotype) -> Haplotype:
    length = len(haplotype.sequence)
    spans = {locus: (length - end, length - begin) for locus, (begin, end) in haplotype.allele_spans.items()}
    alleles = {locus: reverse_complement(allele) for locus, allele in haplotype.alleles.items()}
    return Haplotype(haplotype.name, reverse_complement(haplotype.sequence), spans, alleles)

