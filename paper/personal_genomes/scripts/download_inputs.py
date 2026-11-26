#!/usr/bin/env python3
"""Resume, verify, and index only the required Huang benchmark inputs."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pysam


ROOT = Path(__file__).resolve().parents[1]
VCF_MANIFEST = ROOT / "manifests/genotype_downloads.tsv"
HG19_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz"
HG19_COMPRESSED_BYTES = 948_731_419


def digest(path: Path, algorithm: str) -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def curl(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "curl", "-L", "--fail", "--show-error", "--retry", "8",
            "--retry-all-errors", "--continue-at", "-", "--output",
            str(destination), url,
        ],
        check=True,
    )


def download_vcf(row: dict[str, str]) -> tuple[int, str, str]:
    path = ROOT / row["local_path"]
    expected_size = int(row["compressed_bytes"])
    expected_md5 = row["md5_expected"].lower()
    if not path.exists() or path.stat().st_size != expected_size:
        curl(row["url"], path)
    if path.stat().st_size != expected_size:
        raise RuntimeError(f"Size mismatch after download: {path}")
    observed_md5 = digest(path, "md5")
    if observed_md5 != expected_md5:
        raise RuntimeError(f"MD5 mismatch: {path}: {observed_md5} != {expected_md5}")
    return int(row["chromosome"]), str(path), observed_md5


def download_reference() -> dict[str, str | int]:
    compressed = ROOT / "reference/hg19.fa.gz"
    fasta = ROOT / "reference/hg19.fa"
    if not compressed.exists() or compressed.stat().st_size != HG19_COMPRESSED_BYTES:
        curl(HG19_URL, compressed)
    if compressed.stat().st_size != HG19_COMPRESSED_BYTES:
        raise RuntimeError("hg19.fa.gz size does not match the UCSC HTTP manifest")
    if not fasta.exists():
        temporary = fasta.with_suffix(".fa.partial")
        with gzip.open(compressed, "rb") as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target, length=16 * 1024 * 1024)
        os.replace(temporary, fasta)
    pysam.faidx(str(fasta))
    return {
        "url": HG19_URL,
        "compressed_path": str(compressed.relative_to(ROOT)),
        "compressed_bytes": compressed.stat().st_size,
        "compressed_sha256": digest(compressed, "sha256"),
        "fasta_path": str(fasta.relative_to(ROOT)),
        "fasta_bytes": fasta.stat().st_size,
        "fasta_sha256": digest(fasta, "sha256"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--skip-reference", action="store_true")
    args = parser.parse_args()
    with VCF_MANIFEST.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))

    completed = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(download_vcf, row): row for row in rows}
        for future in as_completed(futures):
            chrom, path, observed_md5 = future.result()
            completed[chrom] = (path, observed_md5)
            print(f"verified chr{chrom}: {path}", flush=True)

    fields = list(rows[0])
    for row in rows:
        row["download_status"] = "verified_raw_gzip"
    with VCF_MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    reference = {} if args.skip_reference else download_reference()
    summary = ROOT / "metadata/download_completion.tsv"
    with summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["key", "value"])
        writer.writerow(["completed_utc", datetime.now(timezone.utc).isoformat()])
        writer.writerow(["vcf_files", len(rows)])
        writer.writerow(["vcf_compressed_bytes", sum(int(row["compressed_bytes"]) for row in rows)])
        for key, value in reference.items():
            writer.writerow([key, value])
    print(f"wrote={summary}")


if __name__ == "__main__":
    main()
