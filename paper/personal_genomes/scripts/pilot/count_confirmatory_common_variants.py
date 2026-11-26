#!/usr/bin/env python3
"""Count common SNVs in one model-independent window for Figure 6.

For each of the 400 confirmatory genes, count biallelic SNVs with cohort minor
allele frequency >= 5% in the canonical 524,288-bp TSS-centered gene window
defined in share_package_500genes/gene_windows.tsv. The 421-sample GEUVADIS
VCFs are used directly. Thus every gene has one burden value shared by all
five models.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from cyvcf2 import VCF


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WINDOWS = ROOT / "share_package_500genes/gene_windows.tsv"
DEFAULT_OUT = ROOT / "pilot_results/final/confirmatory_400_common_variants.tsv"
MAF_THRESHOLD = 0.05
EXPECTED_SAMPLES = 421
EXPECTED_GENES = 400


def vcf_path(chromosome: str) -> Path:
    chrom = chromosome.removeprefix("chr")
    hits = sorted((ROOT / "genotypes/indexed").glob(f"GEUVADIS.chr{chrom}.*.genotypes.vcf.gz"))
    if len(hits) != 1:
        raise RuntimeError(f"Expected one indexed VCF for chr{chrom}; found {hits}")
    return hits[0]


def count_chromosome(chromosome: str, records: list[dict]) -> tuple[str, list[dict]]:
    """Count one chromosome in a separate process."""
    vcf = VCF(str(vcf_path(chromosome)), gts012=True, strict_gt=True, lazy=True)
    if len(vcf.samples) != EXPECTED_SAMPLES:
        raise RuntimeError(f"{chromosome}: expected {EXPECTED_SAMPLES} VCF samples, found {len(vcf.samples)}")
    seqname = chromosome.removeprefix("chr")
    rows = []
    for gene in records:
        n_snv = 0
        n_common = 0
        mafs = []
        region = f"{seqname}:{max(1, int(gene['start0']) + 1)}-{int(gene['end0'])}"
        for variant in vcf(region):
            pos0 = variant.POS - 1
            if pos0 < gene["start0"] or pos0 >= gene["end0"]:
                continue
            if len(variant.REF) != 1 or len(variant.ALT) != 1 or len(variant.ALT[0]) != 1:
                continue
            gt = variant.gt_types
            called = gt != 3
            n_called = int(called.sum())
            if n_called == 0:
                continue
            alt_count = int((gt[called] == 1).sum() + 2 * (gt[called] == 2).sum())
            af = alt_count / (2 * n_called)
            maf = min(af, 1.0 - af)
            if maf <= 0:
                continue
            n_snv += 1
            if maf >= MAF_THRESHOLD:
                n_common += 1
                mafs.append(maf)
        rows.append(
            {
                "gene_id": gene["gene_id"],
                "chromosome": chromosome,
                "TSS": gene["TSS"],
                "start0": gene["start0"],
                "end0": gene["end0"],
                "window_bp": gene["end0"] - gene["start0"],
                "n_segregating_snvs": n_snv,
                "n_common_snvs_maf_ge_0.05": n_common,
                "median_maf_common_snvs": float(np.median(mafs)) if mafs else np.nan,
            }
        )
    vcf.close()
    return chromosome, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--windows", type=Path, default=DEFAULT_WINDOWS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    genes = pd.read_csv(args.windows, sep="\t", dtype={"chromosome": str})
    genes = genes.loc[genes["set"] == "confirmatory_400"].copy()
    if genes["gene_id"].nunique() != EXPECTED_GENES or len(genes) != EXPECTED_GENES:
        raise RuntimeError(f"Expected {EXPECTED_GENES} unique confirmatory genes; found {len(genes)} rows")
    widths = genes["end0"] - genes["start0"]
    if not (widths == 524_288).all():
        raise RuntimeError(f"Gene windows are not uniformly 524,288 bp: {sorted(widths.unique())}")

    groups = [
        (chromosome, chrom_genes.to_dict("records"))
        for chromosome, chrom_genes in genes.groupby("chromosome", sort=False)
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(count_chromosome, chrom, records): chrom for chrom, records in groups}
        for future in as_completed(futures):
            chromosome, chrom_rows = future.result()
            rows.extend(chrom_rows)
            print(f"{chromosome}: {len(chrom_rows)} genes", flush=True)

    out = pd.DataFrame(rows).sort_values("gene_id")
    if len(out) != EXPECTED_GENES or out["gene_id"].nunique() != EXPECTED_GENES:
        raise RuntimeError("Output does not contain exactly 400 unique genes")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, sep="\t", index=False)
    print(f"Wrote {args.out} ({len(out)} genes)")


if __name__ == "__main__":
    main()
