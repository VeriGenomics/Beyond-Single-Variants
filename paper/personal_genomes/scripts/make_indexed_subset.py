#!/usr/bin/env python3
"""Convert one legacy gzip VCF to a 421-sample BGZF+tabix analysis subset."""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python_packages"))

import pysam
from cyvcf2 import VCF


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chromosome", type=int, required=True, choices=range(1, 23))
    args = parser.parse_args()
    with (ROOT / "manifests/genotype_downloads.tsv").open(newline="") as handle:
        row = next(
            row for row in csv.DictReader(handle, delimiter="\t")
            if int(row["chromosome"]) == args.chromosome
        )
    source = ROOT / row["local_path"]
    destination = ROOT / "genotypes/indexed" / row["filename"]
    temporary = destination.with_name(destination.name + ".partial.gz")
    destination.parent.mkdir(parents=True, exist_ok=True)
    samples = [line.strip() for line in (ROOT / "source_repo/consensus/samples.txt").read_text().splitlines() if line.strip()]

    if destination.exists() and Path(str(destination) + ".tbi").exists():
        print(f"already_complete={destination}")
        return
    records = 0
    selected_columns = None
    with gzip.open(source, "rb") as reader, pysam.BGZFile(temporary, "wb") as writer:
        for line in reader:
            if line.startswith(b"#CHROM"):
                columns = line.rstrip(b"\r\n").split(b"\t")
                available = {value.decode(): index for index, value in enumerate(columns[9:], start=9)}
                absent = [sample for sample in samples if sample not in available]
                if absent:
                    raise RuntimeError(f"Missing target samples: {absent}")
                selected_columns = [available[sample] for sample in samples]
                writer.write(b"\t".join(columns[:9] + [columns[index] for index in selected_columns]) + b"\n")
            elif line.startswith(b"#"):
                writer.write(line)
            else:
                if selected_columns is None:
                    raise RuntimeError("Data encountered before #CHROM header")
                columns = line.rstrip(b"\r\n").split(b"\t")
                writer.write(b"\t".join(columns[:9] + [columns[index] for index in selected_columns]) + b"\n")
                records += 1
    os.replace(temporary, destination)
    pysam.tabix_index(str(destination), preset="vcf", force=True)
    check = VCF(str(destination))
    if len(check.samples) != 421:
        raise RuntimeError(f"Indexed subset has {len(check.samples)} samples, expected 421")
    check.close()
    print(f"chromosome={args.chromosome} records={records} output={destination} bytes={destination.stat().st_size}")


if __name__ == "__main__":
    main()
