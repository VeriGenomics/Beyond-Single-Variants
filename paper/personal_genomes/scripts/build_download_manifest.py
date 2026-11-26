#!/usr/bin/env python3
"""Build an exact-byte manifest for the Huang/GEUVADIS inputs.

This script performs HEAD requests only. It intentionally selects the 22
autosomal genotype VCFs and excludes the sites-only VCF from the download set.
"""

from __future__ import annotations

import csv
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = ROOT / "metadata/E-GEUV-1_processed-data_filelist.tsv"
OUT = ROOT / "manifests/genotype_downloads.tsv"
BASE = "https://ftp.ebi.ac.uk/biostudies/fire/E-GEUV-/001/E-GEUV-1/Files/"
VCF_RE = re.compile(r"GEUVADIS\.chr(\d+)\..*\.genotypes\.vcf\.gz$")


def head_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=120) as response:
        value = response.headers.get("Content-Length")
        if value is None:
            raise RuntimeError(f"No Content-Length returned for {url}")
        return int(value)


def main() -> None:
    rows = []
    with SOURCE_MANIFEST.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            match = VCF_RE.search(row["Files"])
            if match:
                chrom = int(match.group(1))
                if 1 <= chrom <= 22:
                    rows.append(
                        {
                            "chromosome": chrom,
                            "filename": Path(row["Files"]).name,
                            "relative_path": row["Files"],
                            "url": BASE + row["Files"],
                            "md5_expected": row["md5"].lower(),
                        }
                    )
    rows.sort(key=lambda row: row["chromosome"])
    if [row["chromosome"] for row in rows] != list(range(1, 23)):
        raise RuntimeError("Expected exactly one genotype VCF for each autosome 1-22")

    with ThreadPoolExecutor(max_workers=8) as pool:
        sizes = list(pool.map(head_size, [row["url"] for row in rows]))
    for row, size in zip(rows, sizes):
        row["compressed_bytes"] = size
        row["compressed_gib"] = f"{size / 2**30:.6f}"
        row["local_path"] = f"genotypes/raw/{row['filename']}"
        row["download_status"] = "pending"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "chromosome",
        "filename",
        "relative_path",
        "compressed_bytes",
        "compressed_gib",
        "md5_expected",
        "url",
        "local_path",
        "download_status",
    ]
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"files={len(rows)}")
    print(f"compressed_bytes={sum(sizes)}")
    print(f"compressed_GiB={sum(sizes) / 2**30:.3f}")
    print(f"wrote={OUT}")


if __name__ == "__main__":
    main()
