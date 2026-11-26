#!/usr/bin/env python3
"""Extract GENCODE exon intervals for Kircher Figure 10 target genes."""

from __future__ import annotations

import os
import argparse
import gzip
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--element_map",
        default=os.environ.get("PROJECT_ROOT", ".") + "/kircher_figure10_inputs/figure10_element_map.tsv",
    )
    ap.add_argument(
        "--gtf",
        default=os.environ.get("REF_DIR", ".") + "/gencode.v39.GRCh38.annotation.gtf",
    )
    ap.add_argument(
        "--out_bed",
        default=os.environ.get("PROJECT_ROOT", ".") + "/kircher_figure10_inputs/target_gene_exons.gencodev39.GRCh38.bed",
    )
    return ap.parse_args()


def open_text(path: str):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path, "rt")


def parse_attrs(text: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for part in text.strip().rstrip(";").split(";"):
        part = part.strip()
        if not part:
            continue
        if " " not in part:
            continue
        key, value = part.split(" ", 1)
        attrs[key] = value.strip().strip('"')
    return attrs


def main() -> None:
    args = parse_args()
    element_map = pd.read_csv(args.element_map, sep="\t")
    genes = sorted({str(g) for g in element_map["target_gene"].dropna().unique()})

    rows = []
    with open_text(args.gtf) as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2] != "exon":
                continue
            attrs = parse_attrs(fields[8])
            gene_name = attrs.get("gene_name", "")
            if gene_name not in genes:
                continue
            chrom = fields[0]
            if not chrom.startswith("chr"):
                chrom = f"chr{chrom}"
            rows.append(
                {
                    "chrom": chrom,
                    "start0": int(fields[3]) - 1,
                    "end0": int(fields[4]),
                    "gene_name": gene_name,
                    "gene_id": attrs.get("gene_id", ""),
                    "transcript_id": attrs.get("transcript_id", ""),
                    "exon_number": attrs.get("exon_number", ""),
                    "strand": fields[6],
                }
            )

    if not rows:
        raise ValueError(f"No exons found for genes={genes}")
    out = pd.DataFrame(rows).drop_duplicates().sort_values(["gene_name", "chrom", "start0", "end0"])
    out_path = Path(args.out_bed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, sep="\t", index=False)
    print(f"wrote={out_path}")
    print(out.groupby("gene_name").size().rename("n_exon_rows").to_string())


if __name__ == "__main__":
    main()
