#!/usr/bin/env python3
"""Finalize VCF sample/header QC and append immutable input provenance."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python_packages"))

import pandas as pd
import pysam
from cyvcf2 import VCF


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    now = datetime.now(timezone.utc).isoformat()
    downloads = pd.read_csv(ROOT / "manifests/genotype_downloads.tsv", sep="\t")
    individuals = pd.read_csv(ROOT / "manifests/individuals.tsv", sep="\t")
    sample_sets = []
    header_qc = []
    for row in downloads.itertuples():
        path = ROOT / row.local_path
        indexed_vcf = ROOT / "genotypes/indexed" / path.name
        indexed_tbi = Path(str(indexed_vcf) + ".tbi")
        if not indexed_vcf.exists() or not indexed_tbi.exists():
            raise RuntimeError(f"Missing 421-sample BGZF/index pair: {indexed_vcf}")
        vcf = VCF(str(path), lazy=True)
        samples = set(vcf.samples)
        sample_sets.append(samples)
        raw_header = vcf.raw_header
        contigs = [line for line in raw_header.splitlines() if line.startswith("##contig=")]
        header_qc.append(
            {
                "chromosome": row.chromosome,
                "n_samples": len(samples),
                "target_samples_present": int(individuals["sample_id"].isin(samples).sum()),
                "contig_header": " | ".join(contigs[:3]),
                "reference_header_lines": " | ".join(
                    line for line in raw_header.splitlines() if line.lower().startswith("##reference")
                ),
                "has_GT_format": 'ID=GT' in raw_header,
                "index_present": indexed_tbi.exists(),
            }
        )
        vcf.close()
    intersection = set.intersection(*sample_sets)
    individuals["present_in_genotype_vcf"] = individuals["sample_id"].isin(intersection)
    individuals.to_csv(ROOT / "manifests/individuals.tsv", sep="\t", index=False)
    pd.DataFrame(header_qc).to_csv(ROOT / "stats/vcf_header_qc.tsv", sep="\t", index=False)
    if not individuals["present_in_genotype_vcf"].all():
        raise RuntimeError("Not all 421 benchmark individuals occur in all 22 VCFs")

    provenance_path = ROOT / "metadata/DATA_PROVENANCE.tsv"
    provenance = pd.read_csv(provenance_path, sep="\t").to_dict("records")
    for row in downloads.itertuples():
        path = ROOT / row.local_path
        provenance.append(
            {
                "source": row.url,
                "source_version": "E-GEUV-1 BioStudies archive, modified 2022-11-01/02",
                "retrieved_utc": now,
                "download_command": "python scripts/download_inputs.py --jobs 4",
                "checksum_type": "md5",
                "checksum": row.md5_expected,
                "bytes": path.stat().st_size,
                "local_path": row.local_path,
                "status": row.download_status,
                "notes": f"chr{row.chromosome} phased biallelic genotype VCF; preserved legacy ordinary-gzip source (not directly tabix-indexable)",
            }
        )
        indexed_vcf = ROOT / "genotypes/indexed" / path.name
        provenance.append(
            {
                "source": row.local_path,
                "source_version": "421-sample byte-preserving column subset",
                "retrieved_utc": now,
                "download_command": f"python scripts/make_indexed_subset.py --chromosome {row.chromosome}",
                "checksum_type": "derived_from_md5_verified_input",
                "checksum": row.md5_expected,
                "bytes": indexed_vcf.stat().st_size,
                "local_path": str(indexed_vcf.relative_to(ROOT)),
                "status": "derived_bgzf_tabix_indexed",
                "notes": "Original VCF metadata and first 9 columns retained verbatim; target samples retained in canonical 421-person order; .tbi alongside",
            }
        )
    reference_meta = dict(pd.read_csv(ROOT / "metadata/download_completion.tsv", sep="\t").astype(str).values)
    for key_prefix, local_path, notes in (
        ("compressed", "reference/hg19.fa.gz", "exact UCSC hg19 compressed FASTA"),
        ("fasta", "reference/hg19.fa", "decompressed hg19 FASTA; faidx index alongside"),
    ):
        path = ROOT / local_path
        provenance.append(
            {
                "source": "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz",
                "source_version": "retrieved current archive object",
                "retrieved_utc": now,
                "download_command": "python scripts/download_inputs.py --jobs 4",
                "checksum_type": "sha256",
                "checksum": reference_meta[f"{key_prefix}_sha256"],
                "bytes": path.stat().st_size,
                "local_path": local_path,
                "status": "verified_and_indexed" if key_prefix == "fasta" else "verified",
                "notes": notes,
            }
        )
    paper = ROOT.parent / "s41588-023-01574-w (1).pdf"
    provenance.append(
        {
            "source": "user-supplied Nature Genetics article; DOI 10.1038/s41588-023-01574-w",
            "source_version": "published 2023-12-06",
            "retrieved_utc": now,
            "download_command": "user supplied local file; linked, not copied",
            "checksum_type": "sha256",
            "checksum": sha256(paper),
            "bytes": paper.stat().st_size,
            "local_path": "reference/Huang_2023_Nature_Genetics.pdf",
            "status": "verified_symlink",
            "notes": "supplied paper",
        }
    )
    pd.DataFrame(provenance).drop_duplicates(["local_path"], keep="last").to_csv(
        provenance_path, sep="\t", index=False
    )

    versions = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "pysam": pysam.__version__,
        "cyvcf2": __import__("cyvcf2").__version__,
        "source_repo_commit": subprocess.check_output(
            ["git", "-C", str(ROOT / "source_repo"), "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    (ROOT / "metadata/software_versions.json").write_text(json.dumps(versions, indent=2) + "\n")
    print(json.dumps({"all_421_in_all_vcfs": True, "headers": header_qc, "versions": versions}, indent=2))


if __name__ == "__main__":
    main()
