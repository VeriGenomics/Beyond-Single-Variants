#!/usr/bin/env python3
"""Count SNV burden and personal haplotype signatures without making FASTAs.

One model window is processed per invocation to keep peak memory bounded. The
VCF is streamed once per chromosome and 128-bit rolling signatures are updated
only for ALT-carrying phased chromosome copies.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python_packages"))

import numpy as np
import pandas as pd
import pysam
from cyvcf2 import VCF


WINDOWS = {"enformer": 393_216, "borzoi": 524_288, "alphagenome": 131_072}
N_SAMPLES = 421
N_HAPS = 842
OFFSET1 = np.uint64(1469598103934665603)
OFFSET2 = np.uint64(7809847782465536322)
PRIME1 = np.uint64(1099511628211)
PRIME2 = np.uint64(14029467366897019727)
MASK64 = (1 << 64) - 1


def quantiles(values: np.ndarray) -> dict[str, float]:
    result = {
        "min": float(np.min(values)),
        "p10": float(np.quantile(values, 0.10)),
        "p25": float(np.quantile(values, 0.25)),
        "median": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "total": float(np.sum(values)),
    }
    return result


def token128(chrom: str, pos: int, ref: str, alt: str) -> tuple[np.uint64, np.uint64]:
    value = f"{chrom}:{pos}:{ref}:{alt}".encode()
    raw = hashlib.blake2b(value, digest_size=16, person=b"PGHAPv1").digest()
    return np.uint64(int.from_bytes(raw[:8], "little")), np.uint64(int.from_bytes(raw[8:], "little"))


def vcf_for_chrom(chrom: str) -> Path:
    hits = sorted((ROOT / "genotypes/indexed").glob(f"GEUVADIS.chr{chrom}.*.genotypes.vcf.gz"))
    if len(hits) != 1:
        raise RuntimeError(f"Expected one VCF for chr{chrom}, found {hits}")
    return hits[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(WINDOWS))
    args = parser.parse_args()
    model = args.model
    width = WINDOWS[model]

    genes = pd.read_csv(ROOT / "manifests/genes.tsv", sep="\t", dtype={"chromosome": str})
    samples = [line.strip() for line in (ROOT / "source_repo/consensus/samples.txt").read_text().splitlines() if line.strip()]
    if len(samples) != N_SAMPLES:
        raise RuntimeError(f"Expected {N_SAMPLES} samples")
    starts = genes["TSS"].astype(np.int64).to_numpy() - 1 - width // 2
    ends = starts + width
    n_genes = len(genes)

    snvs = np.zeros(n_genes, dtype=np.int64)
    alt_alleles = np.zeros(n_genes, dtype=np.int64)
    carrier_calls = np.zeros(n_genes, dtype=np.int64)
    personal = np.zeros((n_genes, N_SAMPLES), dtype=np.uint16)
    het = np.zeros((n_genes, N_SAMPLES), dtype=np.uint16)
    hom_alt = np.zeros((n_genes, N_SAMPLES), dtype=np.uint16)
    sig1 = np.full((n_genes, N_HAPS), OFFSET1, dtype=np.uint64)
    sig2 = np.full((n_genes, N_HAPS), OFFSET2, dtype=np.uint64)
    total_records = included_records = missing_calls = unphased_hets = 0
    ref_alleles_checked = ref_mismatches = 0
    chromosomes_seen = []
    fasta = pysam.FastaFile(str(ROOT / "reference/hg19.fa"))

    for chromosome in sorted(genes["chromosome"].unique(), key=lambda x: int(x.removeprefix("chr"))):
        chrom_number = chromosome.removeprefix("chr")
        gene_indices = genes.index[genes["chromosome"] == chromosome].to_numpy(dtype=np.int64)
        bins: dict[int, list[int]] = defaultdict(list)
        for gi in gene_indices:
            first_bin = max(0, int(starts[gi])) // 1_000_000
            last_bin = max(0, int(ends[gi] - 1)) // 1_000_000
            for bin_index in range(first_bin, last_bin + 1):
                bins[bin_index].append(int(gi))

        path = vcf_for_chrom(chrom_number)
        reference_sequence = fasta.fetch(chromosome).upper()
        vcf = VCF(str(path), gts012=True, strict_gt=True, lazy=True)
        all_samples = set(vcf.samples)
        absent = [sample for sample in samples if sample not in all_samples]
        if absent:
            raise RuntimeError(f"chr{chrom_number}: {len(absent)} target samples absent: {absent[:5]}")
        vcf.set_samples(samples)
        chromosomes_seen.append(chrom_number)
        chrom_included = 0
        for variant in vcf:
            total_records += 1
            if len(variant.REF) != 1 or len(variant.ALT) != 1 or len(variant.ALT[0]) != 1:
                continue
            pos0 = variant.POS - 1
            candidates = bins.get(pos0 // 1_000_000, ())
            overlapping = [gi for gi in candidates if starts[gi] <= pos0 < ends[gi]]
            if not overlapping:
                continue
            ref_alleles_checked += 1
            if pos0 >= len(reference_sequence) or reference_sequence[pos0] != variant.REF.upper():
                ref_mismatches += 1
                raise RuntimeError(
                    f"REF mismatch at {chrom_number}:{variant.POS}: "
                    f"VCF={variant.REF} FASTA={reference_sequence[pos0] if pos0 < len(reference_sequence) else 'OUT_OF_RANGE'}"
                )

            genotype = np.asarray(variant.genotypes, dtype=np.int16)
            alleles = genotype[:, :2]
            missing = np.any(alleles < 0, axis=1)
            if np.any(missing):
                missing_calls += int(np.sum(missing))
                raise RuntimeError(
                    f"Missing target-sample genotype at {chrom_number}:{variant.POS}; "
                    "cannot treat a missing allele as reference in a haplotype signature"
                )
            called = ~missing
            dosage = np.where(called, np.sum(alleles == 1, axis=1), 0).astype(np.int8)
            alt_count = int(dosage.sum())
            called_alleles = int(called.sum()) * 2
            if alt_count == 0 or alt_count == called_alleles:
                continue
            heterozygous = called & (dosage == 1)
            phase = genotype[:, 2].astype(bool)
            unphased_hets += int(np.sum(heterozygous & ~phase))
            if np.any(heterozygous & ~phase):
                raise RuntimeError(f"Unphased heterozygote at {chrom_number}:{variant.POS}")

            carrier = called & (dosage > 0)
            homozygous_alt = called & (dosage == 2)
            hap_alt = np.flatnonzero((alleles == 1).reshape(-1))
            token1, token2 = token128(chrom_number, variant.POS, variant.REF, variant.ALT[0])
            for gi in overlapping:
                snvs[gi] += 1
                alt_alleles[gi] += 1
                carrier_calls[gi] += int(carrier.sum())
                personal[gi, carrier] += 1
                het[gi, heterozygous] += 1
                hom_alt[gi, homozygous_alt] += 1
                sig1[gi, hap_alt] = sig1[gi, hap_alt] * PRIME1 ^ token1
                sig2[gi, hap_alt] = sig2[gi, hap_alt] * PRIME2 ^ token2
            included_records += 1
            chrom_included += 1
        vcf.close()
        del reference_sequence
        print(f"chr{chrom_number}: genes={len(gene_indices)} included_segregating_snvs={chrom_included}", flush=True)

    burden_rows = []
    hap_rows = []
    cost_rows = []
    for gi, gene in genes.iterrows():
        hap_pairs = np.column_stack((sig1[gi], sig2[gi]))
        _, multiplicities = np.unique(hap_pairs, axis=0, return_counts=True)
        unique_haps = len(multiplicities)
        reference_like = int(np.sum((sig1[gi] == OFFSET1) & (sig2[gi] == OFFSET2)))
        diploid = set()
        for sample_index in range(N_SAMPLES):
            first = (int(sig1[gi, 2 * sample_index]), int(sig2[gi, 2 * sample_index]))
            second = (int(sig1[gi, 2 * sample_index + 1]), int(sig2[gi, 2 * sample_index + 1]))
            diploid.add(tuple(sorted((first, second))))
        base = {
            "gene_id": gene["gene_id"],
            "gene_symbol": gene["gene_symbol"],
            "chromosome": gene["chromosome"],
            "TSS": int(gene["TSS"]),
            "strand": gene["strand"],
            "window_start_0based": int(starts[gi]),
            "window_end_0based_exclusive": int(ends[gi]),
            "window_length_bp": width,
        }
        burden_rows.append(
            base
            | {
                "n_distinct_segregating_snvs": int(snvs[gi]),
                "n_distinct_alt_alleles": int(alt_alleles[gi]),
                "n_variant_carrier_calls": int(carrier_calls[gi]),
                "personal_variant_count_min": int(personal[gi].min()),
                "personal_variant_count_mean": float(personal[gi].mean()),
                "personal_variant_count_median": float(np.median(personal[gi])),
                "personal_variant_count_max": int(personal[gi].max()),
                "heterozygous_count_mean": float(het[gi].mean()),
                "heterozygous_count_median": float(np.median(het[gi])),
                "heterozygous_count_max": int(het[gi].max()),
                "homozygous_alt_count_mean": float(hom_alt[gi].mean()),
                "homozygous_alt_count_median": float(np.median(hom_alt[gi])),
                "homozygous_alt_count_max": int(hom_alt[gi].max()),
            }
        )
        hap_rows.append(
            base
            | {
                "total_possible_haplotypes": N_HAPS,
                "n_unique_haplotypes": unique_haps,
                "fraction_unique": unique_haps / N_HAPS,
                "n_reference_like_haplotypes": reference_like,
                "most_common_haplotype_frequency": int(multiplicities.max()),
                "median_haplotype_multiplicity": float(np.median(multiplicities)),
                "maximum_haplotype_multiplicity": int(multiplicities.max()),
                "n_unique_diploid_configurations": len(diploid),
            }
        )
        cost_rows.append(
            base
            | {
                "n_unique_snvs": int(snvs[gi]),
                "n_unique_haplotypes": unique_haps,
                "isolated_snv_passes": 1 + int(alt_alleles[gi]),
                "full_haplotype_passes": unique_haps,
                "total_passes": 1 + int(alt_alleles[gi]) + unique_haps,
            }
        )

    burden = pd.DataFrame(burden_rows)
    haps = pd.DataFrame(hap_rows)
    costs = pd.DataFrame(cost_rows)
    burden.to_csv(ROOT / f"stats/{model}_gene_variant_burden.tsv.gz", sep="\t", index=False)
    haps.to_csv(ROOT / f"stats/{model}_haplotype_dedup.tsv.gz", sep="\t", index=False)
    costs.to_csv(ROOT / f"stats/{model}_per_gene_compute.tsv.gz", sep="\t", index=False)

    n_unique_haps = int(haps["n_unique_haplotypes"].sum())
    n_alt_pairs = int(snvs.sum())
    n_additive = n_genes + n_alt_pairs
    total_passes = n_unique_haps + n_additive
    sorted_cost = np.sort(costs["total_passes"].to_numpy())[::-1]
    summary = {
        "model": model,
        "window_length_bp": width,
        "n_genes": n_genes,
        "n_individuals": N_SAMPLES,
        "raw_haplotype_passes": n_genes * N_HAPS,
        "unique_haplotype_passes": n_unique_haps,
        "haplotype_dedup_factor": n_genes * N_HAPS / n_unique_haps,
        "unique_gene_alt_pairs": n_alt_pairs,
        "additive_passes": n_additive,
        "total_novel_cached_passes": total_passes,
        "snv_burden_distribution": quantiles(snvs),
        "unique_haplotype_distribution": quantiles(haps["n_unique_haplotypes"].to_numpy()),
        "input_qc": {
            "chromosomes_seen": chromosomes_seen,
            "vcf_records_streamed": total_records,
            "segregating_snv_records_overlapping_any_window": included_records,
            "missing_sample_calls": missing_calls,
            "unphased_heterozygous_calls": unphased_hets,
            "ref_alleles_checked_against_hg19": ref_alleles_checked,
            "ref_mismatches": ref_mismatches,
        },
        "compute_concentration": {},
    }
    for fraction in (0.01, 0.05, 0.10):
        count = max(1, int(np.ceil(n_genes * fraction)))
        summary["compute_concentration"][f"top_{int(fraction * 100)}pct_fraction"] = float(sorted_cost[:count].sum() / sorted_cost.sum())
    (ROOT / f"stats/{model}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    costs.nlargest(20, "total_passes").to_csv(ROOT / f"stats/{model}_top20_cost_genes.tsv", sep="\t", index=False)
    print(json.dumps(summary, indent=2), flush=True)
    fasta.close()


if __name__ == "__main__":
    main()
