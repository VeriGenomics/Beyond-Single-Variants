#!/usr/bin/env python3
"""Lift over all Siraj Supplementary Table 4 single-variant MPRA effects to hg38."""

from __future__ import annotations

import os
import argparse
import subprocess
from pathlib import Path

import pandas as pd
import pysam


PROJECT_DIR = Path(os.environ.get("PROJECT_ROOT", "."))
CELL_TYPES = ["A549", "HEPG2", "K562", "SKNSH", "HCT116"]
CANON_CELL = {"HEPG2": "HepG2", "SKNSH": "SK-N-SH"}
RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--supp_table4",
        default=str(PROJECT_DIR / "siraj_supplementary/siraj_supp_table4_mpra_result_summary.tsv.gz"),
    )
    ap.add_argument("--outdir", default=str(PROJECT_DIR / "share/siraj_mpra_hg38_full"))
    ap.add_argument("--liftover_bin", default=str(PROJECT_DIR / "resources/liftover/liftOver"))
    ap.add_argument("--chain", default=str(PROJECT_DIR / "resources/liftover/hg19ToHg38.over.chain.gz"))
    ap.add_argument("--hg38_fa", default=os.environ.get("REF_DIR", ".") + "/hg38.fa")
    ap.add_argument("--chunksize", type=int, default=10_000)
    return ap.parse_args()


def parse_variant_series(variant: pd.Series, prefix: str) -> pd.DataFrame:
    parts = variant.astype(str).str.split(":", n=3, expand=True)
    return pd.DataFrame(
        {
            f"{prefix}_chrom": parts[0],
            f"{prefix}_pos": pd.to_numeric(parts[1], errors="coerce").astype("Int64"),
            f"{prefix}_ref": parts[2].str.upper(),
            f"{prefix}_alt": parts[3].str.upper(),
        }
    )


def revcomp(seq: str) -> str:
    return str(seq).translate(RC_TABLE)[::-1].upper()


def write_bed(table: pd.DataFrame, bed_path: Path) -> None:
    parsed = parse_variant_series(table["Variant"], "hg19")
    bed = pd.DataFrame(
        {
            "chrom": parsed["hg19_chrom"],
            "start": parsed["hg19_pos"].astype(int) - 1,
            "end": parsed["hg19_pos"].astype(int) - 1 + parsed["hg19_ref"].astype(str).str.len(),
            "name": table["Variant"],
            "score": 0,
            "strand": "+",
        }
    )
    bed.to_csv(bed_path, sep="\t", header=False, index=False)


def run_liftover(liftover_bin: Path, bed_in: Path, chain: Path, bed_out: Path, unmapped: Path) -> None:
    cmd = [str(liftover_bin), str(bed_in), str(chain), str(bed_out), str(unmapped)]
    subprocess.run(cmd, check=True)


def read_liftover_bed(path: Path) -> pd.DataFrame:
    cols = ["hg38_chrom", "hg38_start0", "hg38_end", "variant_hg19", "score", "liftover_strand"]
    lifted = pd.read_csv(path, sep="\t", header=None, names=cols)
    return lifted.drop(columns=["score"])


def add_hg38_variant_fields(lifted: pd.DataFrame) -> pd.DataFrame:
    orig = parse_variant_series(lifted["variant_hg19"], "hg19")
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
        "Active (any cell-type)",
        "emVar (any cell-type)",
    ]
    rows = []
    for cell in CELL_TYPES:
        rows.append(
            pd.DataFrame(
                {
                    **{col: wide[col] for col in common if col in wide.columns},
                    "cell_type": CANON_CELL.get(cell, cell),
                    "siraj_table4_cell_type": cell,
                    "allele1_log2FC_activity": pd.to_numeric(
                        wide.get(f"allele1 log2FC activity in {cell}"), errors="coerce"
                    ),
                    "allele2_log2FC_activity": pd.to_numeric(
                        wide.get(f"allele2 log2FC activity in {cell}"), errors="coerce"
                    ),
                    "log2FC_activity": pd.to_numeric(
                        wide.get(f"log2FC activity in {cell}", wide.get(f"log2FCactivity in {cell}")),
                        errors="coerce",
                    ),
                    "active": wide.get(f"active in {cell}"),
                    "log2Skew": pd.to_numeric(wide.get(f"log2Skew in {cell}"), errors="coerce"),
                    "emVar": wide.get(f"emVar in {cell}"),
                    "log2Skew_SE": pd.to_numeric(
                        wide.get(f"log2Skew SE in {cell}", wide.get(f"log2Skew.SE_{cell}")),
                        errors="coerce",
                    ),
                    "log2Skew_FDR": pd.to_numeric(
                        wide.get(f"log2Skew FDR in {cell}", wide.get(f"log2Skew FDR  in {cell}")),
                        errors="coerce",
                    ),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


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


def write_merged_outputs_streaming(
    supp_table4: Path,
    lifted: pd.DataFrame,
    outdir: Path,
    chunksize: int,
) -> tuple[int, int]:
    wide_path = outdir / "siraj_supp_table4_mpra_result_summary.hg38.full.wide.tsv.gz"
    long_path = outdir / "siraj_supp_table4_mpra_result_summary.hg38.full.long.tsv.gz"
    wide_rows = 0
    long_rows = 0
    long_nonmissing = {CANON_CELL.get(cell, cell): 0 for cell in CELL_TYPES}
    wide_header = True
    long_header = True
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
    import gzip

    with gzip.open(wide_path, "wt") as wide_fh, gzip.open(long_path, "wt") as long_fh:
        for chunk in pd.read_csv(supp_table4, sep="\t", chunksize=chunksize, low_memory=False):
            merged = chunk.merge(lifted_small, left_on="Variant", right_on="variant_hg19", how="inner")
            merged = merged.drop(columns=["Variant"])
            merged = reorder_wide_columns(merged)
            merged.to_csv(wide_fh, sep="\t", index=False, header=wide_header)
            wide_header = False
            wide_rows += len(merged)

            long = make_long(merged)
            long.to_csv(long_fh, sep="\t", index=False, header=long_header)
            long_header = False
            long_rows += len(long)
            counts = long.groupby("cell_type")["log2Skew"].apply(lambda s: int(s.notna().sum()))
            for cell, count in counts.items():
                long_nonmissing[cell] = long_nonmissing.get(cell, 0) + int(count)

    return wide_rows, long_rows, long_nonmissing


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    workdir = outdir / "liftover_work"
    workdir.mkdir(exist_ok=True)

    supp_variants = pd.read_csv(args.supp_table4, sep="\t", usecols=["Variant"])
    supp = supp_variants.drop_duplicates("Variant").copy()
    supp = supp.drop_duplicates("Variant").copy()

    bed_in = workdir / "siraj_table4.hg19.bed"
    bed_out = workdir / "siraj_table4.hg38.lifted.bed"
    unmapped = workdir / "siraj_table4.hg19.unmapped.bed"
    write_bed(supp, bed_in)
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
    lifted[front].to_csv(outdir / "siraj_supp_table4_hg19_to_hg38_liftover_map.tsv.gz", sep="\t", index=False, compression="gzip")
    wide_rows, long_rows, long_nonmissing = write_merged_outputs_streaming(
        Path(args.supp_table4), lifted, outdir, args.chunksize
    )

    print(f"supp_unique_variants={len(supp)}")
    print(f"lifted_rows={len(lifted)}")
    print(f"wide_rows={wide_rows}")
    print(f"long_rows={long_rows}")
    print("hg38_ref_check_counts:")
    print(lifted["hg38_ref_check"].value_counts(dropna=False).to_string())
    print("nonmissing_log2Skew_by_cell_type:")
    print(pd.Series(long_nonmissing).to_string())


if __name__ == "__main__":
    main()
