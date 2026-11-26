#!/usr/bin/env python3
"""Lift over Abell Supplementary Table S4 single-variant MPRA effects to hg38."""

from __future__ import annotations

import os
import argparse
import gzip
import subprocess
from pathlib import Path

import pandas as pd
import pysam


PROJECT_DIR = Path(os.environ.get("PROJECT_ROOT", "."))
RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--supp_table_s4",
        default=str(PROJECT_DIR / "abell_supplementary/SupplementaryTableS4.txt"),
    )
    ap.add_argument("--outdir", default=str(PROJECT_DIR / "share/abell_mpra_hg38_full"))
    ap.add_argument("--liftover_bin", default=str(PROJECT_DIR / "resources/liftover/liftOver"))
    ap.add_argument("--chain", default=str(PROJECT_DIR / "resources/liftover/hg19ToHg38.over.chain.gz"))
    ap.add_argument("--hg38_fa", default=os.environ.get("REF_DIR", ".") + "/hg38.fa")
    ap.add_argument("--chunksize", type=int, default=10_000)
    return ap.parse_args()


def revcomp(seq: str) -> str:
    return str(seq).translate(RC_TABLE)[::-1].upper()


def add_variant_hg19(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hg19_chrom"] = out["chrom"].astype(str)
    out["hg19_pos"] = pd.to_numeric(out["pos"], errors="coerce").astype("Int64")
    out["hg19_ref"] = out["ref"].astype(str).str.upper()
    out["hg19_alt"] = out["alt"].astype(str).str.upper()
    out["variant_hg19"] = (
        out["hg19_chrom"].astype(str)
        + ":"
        + out["hg19_pos"].astype(str)
        + ":"
        + out["hg19_ref"].astype(str)
        + ":"
        + out["hg19_alt"].astype(str)
    )
    return out


def write_bed(unique_variants: pd.DataFrame, bed_path: Path) -> None:
    bed = pd.DataFrame(
        {
            "chrom": unique_variants["hg19_chrom"],
            "start": unique_variants["hg19_pos"].astype(int) - 1,
            "end": unique_variants["hg19_pos"].astype(int)
            - 1
            + unique_variants["hg19_ref"].astype(str).str.len(),
            "name": unique_variants["variant_hg19"],
            "score": 0,
            "strand": "+",
        }
    )
    bed.to_csv(bed_path, sep="\t", header=False, index=False)


def run_liftover(liftover_bin: Path, bed_in: Path, chain: Path, bed_out: Path, unmapped: Path) -> None:
    subprocess.run([str(liftover_bin), str(bed_in), str(chain), str(bed_out), str(unmapped)], check=True)


def read_liftover_bed(path: Path) -> pd.DataFrame:
    cols = ["hg38_chrom", "hg38_start0", "hg38_end", "variant_hg19", "score", "liftover_strand"]
    return pd.read_csv(path, sep="\t", header=None, names=cols).drop(columns=["score"])


def parse_variant_hg19(variant_hg19: pd.Series) -> pd.DataFrame:
    parts = variant_hg19.astype(str).str.split(":", n=3, expand=True)
    return pd.DataFrame(
        {
            "hg19_chrom": parts[0],
            "hg19_pos": pd.to_numeric(parts[1], errors="coerce").astype("Int64"),
            "hg19_ref": parts[2].str.upper(),
            "hg19_alt": parts[3].str.upper(),
        }
    )


def add_hg38_variant_fields(lifted: pd.DataFrame) -> pd.DataFrame:
    orig = parse_variant_hg19(lifted["variant_hg19"])
    out = pd.concat([lifted.reset_index(drop=True), orig.reset_index(drop=True)], axis=1)
    minus = out["liftover_strand"].eq("-")
    out["hg38_pos"] = out["hg38_start0"] + 1
    out["hg38_ref"] = out["hg19_ref"]
    out["hg38_alt"] = out["hg19_alt"]
    if minus.any():
        out.loc[minus, "hg38_ref"] = out.loc[minus, "hg19_ref"].map(revcomp)
        out.loc[minus, "hg38_alt"] = out.loc[minus, "hg19_alt"].map(revcomp)
    out["variant_hg38"] = (
        out["hg38_chrom"].astype(str)
        + ":"
        + out["hg38_pos"].astype(str)
        + ":"
        + out["hg38_ref"].astype(str)
        + ":"
        + out["hg38_alt"].astype(str)
    )
    return out


def add_ref_check(lifted: pd.DataFrame, hg38_fa: Path) -> pd.DataFrame:
    fa = pysam.FastaFile(str(hg38_fa))
    checks = []
    seqs = []
    for row in lifted.itertuples(index=False):
        ref = str(row.hg38_ref).upper()
        try:
            seq = fa.fetch(str(row.hg38_chrom), int(row.hg38_start0), int(row.hg38_start0) + len(ref)).upper()
        except Exception:
            seq = ""
        seqs.append(seq)
        checks.append("match" if seq == ref else "mismatch")
    fa.close()
    lifted["hg38_reference_sequence"] = seqs
    lifted["hg38_ref_check"] = checks
    return lifted


def reorder_wide_columns(wide: pd.DataFrame) -> pd.DataFrame:
    front = [
        "variant_hg38",
        "variant_hg19",
        "hg38_chrom",
        "hg38_pos",
        "hg38_ref",
        "hg38_alt",
        "hg19_chrom",
        "hg19_pos",
        "hg19_ref",
        "hg19_alt",
        "liftover_status",
        "liftover_strand",
        "hg38_ref_check",
        "hg38_reference_sequence",
    ]
    return wide[front + [c for c in wide.columns if c not in front]]


def make_long(wide: pd.DataFrame) -> pd.DataFrame:
    common = [
        "variant_hg38",
        "variant_hg19",
        "hg38_chrom",
        "hg38_pos",
        "hg38_ref",
        "hg38_alt",
        "hg19_chrom",
        "hg19_pos",
        "hg19_ref",
        "hg19_alt",
        "liftover_status",
        "liftover_strand",
        "hg38_ref_check",
        "pool",
        "varID",
        "geneID",
        "strand",
        "haplo",
    ]
    out = pd.DataFrame({col: wide[col] for col in common if col in wide.columns})
    out["cell_type"] = "GM12878"
    out["abell_table"] = "SupplementaryTableS4"
    for col in [
        "baseMean_expr",
        "log2FoldChange_expr",
        "lfcSE_expr",
        "stat_expr",
        "pvalue_expr",
        "padj_expr",
        "baseMean_allele",
        "log2FoldChange_allele",
        "lfcSE_allele",
        "stat_allele",
        "pvalue_allele",
        "padj_allele",
    ]:
        out[col] = pd.to_numeric(wide[col], errors="coerce") if col in wide.columns else pd.NA
    return out


def write_outputs_streaming(
    supp_table_s4: Path,
    lifted: pd.DataFrame,
    outdir: Path,
    chunksize: int,
) -> tuple[int, int, int, int]:
    wide_path = outdir / "abell_supp_table_s4_single_variant_effects.hg38.full.wide.tsv.gz"
    long_path = outdir / "abell_supp_table_s4_single_variant_effects.hg38.full.long.tsv.gz"
    lift_cols = [
        "variant_hg19",
        "variant_hg38",
        "hg38_chrom",
        "hg38_pos",
        "hg38_ref",
        "hg38_alt",
        "hg19_chrom",
        "hg19_pos",
        "hg19_ref",
        "hg19_alt",
        "liftover_status",
        "liftover_strand",
        "hg38_ref_check",
        "hg38_reference_sequence",
    ]
    lifted_small = lifted[lift_cols].copy()
    wide_rows = 0
    long_rows = 0
    nonmissing_expr = 0
    nonmissing_allele = 0

    with gzip.open(wide_path, "wt") as wide_fh, gzip.open(long_path, "wt") as long_fh:
        wide_header = True
        long_header = True
        for chunk in pd.read_csv(supp_table_s4, sep="\t", chunksize=chunksize, low_memory=False):
            chunk = add_variant_hg19(chunk)
            merged = chunk.merge(lifted_small, on="variant_hg19", how="inner", suffixes=("", "_lifted"))
            merged = merged.drop(columns=["chrom", "pos", "ref", "alt"])
            merged = reorder_wide_columns(merged)
            merged.to_csv(wide_fh, sep="\t", index=False, header=wide_header)
            wide_header = False
            wide_rows += len(merged)

            long = make_long(merged)
            long.to_csv(long_fh, sep="\t", index=False, header=long_header)
            long_header = False
            long_rows += len(long)
            nonmissing_expr += int(long["log2FoldChange_expr"].notna().sum())
            nonmissing_allele += int(long["log2FoldChange_allele"].notna().sum())

    return wide_rows, long_rows, nonmissing_expr, nonmissing_allele


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    workdir = outdir / "liftover_work"
    workdir.mkdir(exist_ok=True)

    id_cols = ["chrom", "pos", "ref", "alt"]
    supp_ids = pd.read_csv(args.supp_table_s4, sep="\t", usecols=id_cols, low_memory=False)
    supp_ids = add_variant_hg19(supp_ids)
    unique_variants = supp_ids.drop_duplicates("variant_hg19").copy()

    bed_in = workdir / "abell_s4.hg19.bed"
    bed_out = workdir / "abell_s4.hg38.lifted.bed"
    unmapped = workdir / "abell_s4.hg19.unmapped.bed"
    write_bed(unique_variants, bed_in)
    run_liftover(Path(args.liftover_bin), bed_in, Path(args.chain), bed_out, unmapped)

    lifted = read_liftover_bed(bed_out)
    lifted = add_hg38_variant_fields(lifted)
    lifted = add_ref_check(lifted, Path(args.hg38_fa))
    lifted["liftover_status"] = "lifted"

    front = [
        "variant_hg38",
        "variant_hg19",
        "hg38_chrom",
        "hg38_pos",
        "hg38_ref",
        "hg38_alt",
        "hg19_chrom",
        "hg19_pos",
        "hg19_ref",
        "hg19_alt",
        "liftover_status",
        "liftover_strand",
        "hg38_ref_check",
        "hg38_reference_sequence",
    ]
    lifted[front].to_csv(
        outdir / "abell_supp_table_s4_hg19_to_hg38_liftover_map.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )

    wide_rows, long_rows, nonmissing_expr, nonmissing_allele = write_outputs_streaming(
        Path(args.supp_table_s4), lifted, outdir, args.chunksize
    )

    print(f"s4_rows={len(supp_ids)}")
    print(f"s4_unique_variants={len(unique_variants)}")
    print(f"lifted_rows={len(lifted)}")
    print(f"wide_rows={wide_rows}")
    print(f"long_rows={long_rows}")
    print(f"nonmissing_log2FoldChange_expr={nonmissing_expr}")
    print(f"nonmissing_log2FoldChange_allele={nonmissing_allele}")
    print("hg38_ref_check_counts:")
    print(lifted["hg38_ref_check"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
