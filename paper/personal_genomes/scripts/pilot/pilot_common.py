"""Shared, model-agnostic machinery for the 100-gene full-vs-additive pilot.

Builds TSS-centered reference windows and real phased personal haplotype
sequences on the fly from the indexed per-chromosome GEUVADIS VCFs and hg19,
without ever materializing FASTA files. One VariantFile/FastaFile handle is
reused across genes on the same chromosome.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pysam

ROOT = Path(__file__).resolve().parents[2]

WINDOWS = {"enformer": 393_216, "borzoi": 524_288, "alphagenome": 131_072}
N_SAMPLES = 421


def load_samples() -> list[str]:
    samples = [
        line.strip()
        for line in (ROOT / "source_repo/consensus/samples.txt").read_text().splitlines()
        if line.strip()
    ]
    if len(samples) != N_SAMPLES:
        raise RuntimeError(f"Expected {N_SAMPLES} samples, found {len(samples)}")
    return samples


def gene_window(tss_1based: int, width: int) -> tuple[int, int]:
    """0-based half-open [start, end) window, TSS placed at the exact center."""
    start = tss_1based - 1 - width // 2
    end = start + width
    return start, end


@dataclass
class GeneHaplotypeData:
    ref_seq: str
    variants: list[tuple[int, str, str]]  # (0-based offset within window, ref, alt)
    hap_variants: dict[tuple[int, int], frozenset[int]]  # (sample_idx, copy) -> variant indices
    n_biallelic_snv_records_seen: int


class ChromReader:
    """Caches one FastaFile handle and lazily opened per-chromosome VariantFiles."""

    def __init__(self) -> None:
        self.fasta = pysam.FastaFile(str(ROOT / "reference/hg19.fa"))
        self._vcf_cache: dict[str, pysam.VariantFile] = {}

    def _vcf_path(self, chrom_number: str) -> Path:
        hits = sorted((ROOT / "genotypes/indexed").glob(f"GEUVADIS.chr{chrom_number}.*.genotypes.vcf.gz"))
        if len(hits) != 1:
            raise RuntimeError(f"Expected one indexed VCF for chr{chrom_number}, found {hits}")
        return hits[0]

    def _vcf(self, chrom_number: str) -> pysam.VariantFile:
        if chrom_number not in self._vcf_cache:
            self._vcf_cache[chrom_number] = pysam.VariantFile(str(self._vcf_path(chrom_number)))
        return self._vcf_cache[chrom_number]

    def build_gene_data(self, chromosome: str, tss_1based: int, width: int, samples: list[str]) -> GeneHaplotypeData:
        start, end = gene_window(tss_1based, width)
        # A TSS closer to a chromosome end than half the model's window (e.g.
        # ENSG00000187624 / C17orf97, TSS=260,118 on chr17, with Borzoi's
        # 524,288bp window) makes start (or end) run off the chromosome.
        # Pad with 'N' rather than erroring, matching the convention Huang et
        # al.'s own FastaStringExtractor and the single-variant runners use
        # (e.g. paper/zero_shot/s2f_enformer_borzoi_alphagenome/scripts/
        # run_borzoi_variant_predictions.py). No real
        # variant can ever fall in the padded region since it doesn't
        # correspond to real genomic coordinates.
        chrom_len = self.fasta.get_reference_length(chromosome)
        left_pad = max(0, -start)
        right_pad = max(0, end - chrom_len)
        fetch_start = max(0, start)
        fetch_end = min(chrom_len, end)
        ref_seq = "N" * left_pad + self.fasta.fetch(chromosome, fetch_start, fetch_end).upper() + "N" * right_pad
        if len(ref_seq) != width:
            raise RuntimeError(
                f"{chromosome}:{start}-{end} produced {len(ref_seq)} bp after padding, expected {width}"
            )

        chrom_number = chromosome.removeprefix("chr")
        vcf = self._vcf(chrom_number)

        variants: list[tuple[int, str, str]] = []
        hap_variants: dict[tuple[int, int], list[int]] = {
            (s_idx, copy): [] for s_idx in range(len(samples)) for copy in (0, 1)
        }
        n_seen = 0
        # pysam region fetch is 0-based, half-open, matching [start, end).
        for record in vcf.fetch(chrom_number, max(start, 0), end):
            n_seen += 1
            if record.alts is None or len(record.alts) != 1:
                continue
            ref_allele = record.ref
            alt_allele = record.alts[0]
            if len(ref_allele) != 1 or len(alt_allele) != 1:
                continue
            offset = (record.pos - 1) - start
            if offset < 0 or offset >= width:
                continue
            if ref_seq[offset] != ref_allele.upper():
                raise RuntimeError(
                    f"REF mismatch at {chromosome}:{record.pos} fasta={ref_seq[offset]} vcf={ref_allele}"
                )

            carriers: list[tuple[int, int]] = []
            any_carrier = False
            for s_idx, sample in enumerate(samples):
                gt = record.samples[sample]["GT"]
                phased = record.samples[sample].phased
                if gt is None or None in gt:
                    continue
                if not phased and gt[0] != gt[1]:
                    raise RuntimeError(f"Unphased heterozygous GT at {chromosome}:{record.pos} sample={sample}")
                if gt[0] == 1:
                    carriers.append((s_idx, 0))
                    any_carrier = True
                if gt[1] == 1:
                    carriers.append((s_idx, 1))
                    any_carrier = True
            if not any_carrier:
                continue

            variant_idx = len(variants)
            variants.append((offset, ref_allele.upper(), alt_allele.upper()))
            for key in carriers:
                hap_variants[key].append(variant_idx)

        frozen_hap_variants = {key: frozenset(idxs) for key, idxs in hap_variants.items()}
        return GeneHaplotypeData(
            ref_seq=ref_seq,
            variants=variants,
            hap_variants=frozen_hap_variants,
            n_biallelic_snv_records_seen=n_seen,
        )


def apply_variants(ref_seq: str, variants: list[tuple[int, str, str]], variant_idxs: frozenset[int]) -> str:
    if not variant_idxs:
        return ref_seq
    chars = list(ref_seq)
    for vi in variant_idxs:
        offset, _ref, alt = variants[vi]
        chars[offset] = alt
    return "".join(chars)


def load_gene_expression_key(genes_tsv: str | Path = ROOT / "manifests/genes.tsv") -> pd.DataFrame:
    """gene_id -> gene_symbol -> GEUVADIS expression-column key.

    gene_id (Ensembl) is the primary key used throughout this pilot's own
    outputs. Huang's released expression/prediction tables, however, are
    only indexed by lowercased gene_symbol -- they carry no gene_id column at
    all -- so a symbol bridge is unavoidable for joining against them. This
    helper makes that bridge explicit and safe: it asserts the mapping is
    unambiguous (no two gene_ids sharing a non-null symbol) and flags genes
    with no usable symbol instead of silently dropping or mismatching them.
    """

    genes = pd.read_csv(genes_tsv, sep="\t", dtype={"chromosome": str})
    genes["expr_key"] = genes["gene_symbol"].astype(str).str.lower()
    has_symbol = genes["gene_symbol"].notna() & (genes["gene_symbol"].astype(str) != "")
    genes.loc[~has_symbol, "expr_key"] = pd.NA

    dupes = genes.loc[has_symbol].duplicated("expr_key", keep=False)
    if dupes.any():
        raise RuntimeError(
            "Ambiguous gene_id -> gene_symbol mapping, cannot safely join to Huang's "
            f"symbol-indexed tables: {genes.loc[has_symbol][dupes][['gene_id', 'gene_symbol']].to_dict('records')}"
        )

    return genes[["gene_id", "gene_symbol", "expr_key"]]
