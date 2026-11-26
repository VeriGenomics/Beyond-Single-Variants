#!/usr/bin/env python3
"""Batch-score Kircher variants with Borzoi RNA exon-logSED."""

from __future__ import annotations

import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pysam
import torch
from borzoi_pytorch import Borzoi

from variant_prediction_common import (
    DEFAULT_BORZOI_TARGET_MAPPING_TSV,
    parse_borzoi_targets,
    read_borzoi_targets_text,
    select_borzoi_targets_by_cell_type,
    select_borzoi_targets_by_mapping,
    summarize_long_predictions,
)


TARGETS_URL = "https://raw.githubusercontent.com/calico/borzoi/main/examples/targets_human.txt"
SEQ_LEN = 524_288
SNP_BIN = 3072
BIN_WIDTH = 32
PRED_COLUMNS = [
    "source_table",
    "cell_type",
    "variant_id",
    "chrom",
    "pos",
    "ref",
    "alt",
    "target_gene",
    "target_index",
    "target_description",
    "borzoi_delta_log1p",
    "interval_start",
    "interval_end",
    "output_start0",
    "n_exon_bins",
]

_LUT = np.zeros(256, dtype=np.int8) + 4
_LUT[ord("A")] = 0
_LUT[ord("C")] = 1
_LUT[ord("G")] = 2
_LUT[ord("T")] = 3
_LUT[ord("N")] = 4


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest_tsv",
        default=os.environ.get("PROJECT_ROOT", ".") + "/kircher_figure10_inputs/variant_manifest.tsv",
    )
    ap.add_argument(
        "--exons_bed",
        default=os.environ.get("PROJECT_ROOT", ".") + "/kircher_figure10_inputs/target_gene_exons.gencodev39.GRCh38.bed",
    )
    ap.add_argument("--source_table", required=True)
    ap.add_argument("--cell_type", required=True)
    ap.add_argument("--shard_index", type=int, required=True)
    ap.add_argument("--num_shards", type=int, required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument(
        "--hg38_fa",
        default=os.environ.get("REF_DIR", ".") + "/hg38.p14.fa",
    )
    ap.add_argument("--model", default="johahi/borzoi-replicate-0")
    ap.add_argument("--targets_txt", default="")
    ap.add_argument("--target_mapping_tsv", default=DEFAULT_BORZOI_TARGET_MAPPING_TSV)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", action="store_true")
    return ap.parse_args()


def load_shard_rows(args: argparse.Namespace) -> pd.DataFrame:
    df = pd.read_csv(args.manifest_tsv, sep="\t")
    df = df[(df["source_table"] == args.source_table) & (df["cell_type"] == args.cell_type)].copy()
    df = df.sort_values(["chrom", "pos", "ref", "alt"]).reset_index(drop=True)
    shard_size = (len(df) + args.num_shards - 1) // args.num_shards
    start = args.shard_index * shard_size
    end = min(len(df), (args.shard_index + 1) * shard_size)
    return df.iloc[start:end].copy()


def fetch_window_centered(fa: pysam.FastaFile, chrom: str, pos1: int, length: int) -> tuple[int, str]:
    half = length // 2
    start0 = (pos1 - 1) - half
    end0 = start0 + length
    left_pad = max(0, -start0)
    right_pad = max(0, end0 - fa.get_reference_length(chrom))
    start0_clamped = max(0, start0)
    end0_clamped = min(fa.get_reference_length(chrom), end0)
    seq = fa.fetch(chrom, start0_clamped, end0_clamped).upper()
    if left_pad:
        seq = "N" * left_pad + seq
    if right_pad:
        seq = seq + "N" * right_pad
    return start0, (seq + "N" * length)[:length]


def seq_to_one_hot(seq: str) -> np.ndarray:
    idx = _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    one_hot = np.zeros((4, len(seq)), dtype=np.float32)
    valid = idx < 4
    one_hot[idx[valid], np.arange(len(seq))[valid]] = 1.0
    return one_hot


def load_rna_targets(source_table: str, cell_type: str, targets_txt: str = "", mapping_tsv: str = "") -> pd.DataFrame:
    text = read_borzoi_targets_text(targets_txt, url=TARGETS_URL)
    targets_df = parse_borzoi_targets(text)
    mapped = select_borzoi_targets_by_mapping(
        targets_df,
        source_table=source_table,
        modalities=["rna"],
        mapping_tsv=mapping_tsv,
    )
    if not mapped.empty:
        return mapped
    return select_borzoi_targets_by_cell_type(targets_df, cell_type, rna_only=True)


def write_no_prediction_outputs(
    rows: pd.DataFrame,
    pred_path: Path,
    summary_path: Path,
    fail_path: Path,
    error: str,
) -> None:
    pd.DataFrame(columns=PRED_COLUMNS).to_csv(pred_path, sep="\t", index=False, compression="gzip")
    pd.DataFrame().to_csv(summary_path, sep="\t", index=False)
    failures = []
    for _, row in rows.iterrows():
        failures.append(
            {
                "variant_id": row["variant_id"],
                "source_table": row["source_table"],
                "cell_type": row["cell_type"],
                "chrom": row["chrom"],
                "pos": row["pos"],
                "ref": row["ref"],
                "alt": row["alt"],
                "error": error,
            }
        )
    pd.DataFrame(failures).to_csv(fail_path, sep="\t", index=False)


def merge_intervals(intervals: pd.DataFrame) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start0, end0 in intervals[["start0", "end0"]].drop_duplicates().sort_values(["start0", "end0"]).itertuples(index=False):
        start0 = int(start0)
        end0 = int(end0)
        if not merged or start0 > merged[-1][1]:
            merged.append((start0, end0))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end0))
    return merged


def exon_bins(exons: pd.DataFrame, gene: str, chrom: str, output_start0: int, n_bins: int) -> np.ndarray:
    intervals = exons[(exons["gene_name"] == gene) & (exons["chrom"] == chrom)]
    if intervals.empty:
        return np.array([], dtype=np.int64)
    bins: set[int] = set()
    output_end0 = output_start0 + n_bins * BIN_WIDTH
    for start0, end0 in merge_intervals(intervals):
        lo = max(start0, output_start0)
        hi = min(end0, output_end0)
        if lo >= hi:
            continue
        first = max(0, (lo - output_start0) // BIN_WIDTH)
        last = min(n_bins - 1, (hi - 1 - output_start0) // BIN_WIDTH)
        bins.update(range(first, last + 1))
    return np.array(sorted(bins), dtype=np.int64)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    rows = load_shard_rows(args)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    shard_name = f"shard_{args.shard_index:05d}_{args.source_table}_{args.cell_type}"
    pred_path = outdir / f"{shard_name}.predictions.tsv.gz"
    summary_path = outdir / f"{shard_name}.variant_summary.tsv"
    fail_path = outdir / f"{shard_name}.failures.tsv"
    track_path = outdir / f"{args.source_table}_{args.cell_type}.rna_track_manifest.tsv"

    track_df = load_rna_targets(args.source_table, args.cell_type, args.targets_txt, args.target_mapping_tsv)
    if track_df.empty:
        write_no_prediction_outputs(
            rows,
            pred_path,
            summary_path,
            fail_path,
            error=f"No Borzoi RNA targets matched cell_type={args.cell_type}",
        )
        print(f"wrote_predictions={pred_path}")
        print(f"wrote_summary={summary_path}")
        print(f"wrote_failures={fail_path}")
        print(f"n_variants={len(rows)} n_prediction_rows=0 n_failures={len(rows)}")
        return
    track_df.to_csv(track_path, sep="\t", index=False)
    target_idxs = track_df["target_index"].tolist()
    exons = pd.read_csv(args.exons_bed, sep="\t")

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    model = Borzoi.from_pretrained(args.model).to(device).eval()
    fa = pysam.FastaFile(args.hg38_fa)

    predictions: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    for _, row in rows.iterrows():
        chrom = str(row["chrom"])
        pos1 = int(row["pos"])
        ref = str(row["ref"]).upper()
        alt = str(row["alt"]).upper()
        if not bool(row["is_snv"]):
            failures.append(
                {
                    "variant_id": row["variant_id"],
                    "source_table": row["source_table"],
                    "cell_type": row["cell_type"],
                    "chrom": chrom,
                    "pos": pos1,
                    "ref": ref,
                    "alt": alt,
                    "error": "Borzoi exon-RNA runner currently supports SNVs only",
                }
            )
            continue
        try:
            start0, ref_seq = fetch_window_centered(fa, chrom, pos1, SEQ_LEN)
            offset = (pos1 - 1) - start0
            if ref_seq[offset].upper() != ref:
                raise ValueError(f"Reference mismatch fasta={ref_seq[offset].upper()} expected={ref}")
            output_start0 = start0 + (SEQ_LEN // 2) - (SNP_BIN * BIN_WIDTH)
            bins = exon_bins(exons, str(row["target_gene"]), chrom, output_start0, SNP_BIN * 2)
            if len(bins) == 0:
                raise ValueError(f"No target-gene exon bins in Borzoi output window for gene={row['target_gene']}")

            alt_seq = ref_seq[:offset] + alt + ref_seq[offset + 1 :]
            ref_tensor = torch.from_numpy(seq_to_one_hot(ref_seq)).unsqueeze(0).to(device)
            alt_tensor = torch.from_numpy(seq_to_one_hot(alt_seq)).unsqueeze(0).to(device)
            autocast = torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(args.amp and str(device).startswith("cuda")),
            )
            with autocast:
                ref_pred = model(ref_tensor).float()[0, target_idxs, :]
                alt_pred = model(alt_tensor).float()[0, target_idxs, :]

            ref_sum = ref_pred[:, bins].sum(dim=1).cpu().numpy()
            alt_sum = alt_pred[:, bins].sum(dim=1).cpu().numpy()
            delta = np.log1p(alt_sum) - np.log1p(ref_sum)
            for idx, track_row in track_df.reset_index(drop=True).iterrows():
                predictions.append(
                    {
                        "source_table": row["source_table"],
                        "cell_type": row["cell_type"],
                        "variant_id": row["variant_id"],
                        "chrom": chrom,
                        "pos": pos1,
                        "ref": ref,
                        "alt": alt,
                        "target_gene": row["target_gene"],
                        "target_index": int(track_row["target_index"]),
                        "target_description": track_row["target_description"],
                        "borzoi_delta_log1p": float(delta[idx]),
                        "interval_start": start0,
                        "interval_end": start0 + SEQ_LEN,
                        "output_start0": output_start0,
                        "n_exon_bins": int(len(bins)),
                    }
                )
        except Exception as exc:  # noqa: BLE001
            failures.append(
                {
                    "variant_id": row["variant_id"],
                    "source_table": row["source_table"],
                    "cell_type": row["cell_type"],
                    "chrom": chrom,
                    "pos": pos1,
                    "ref": ref,
                    "alt": alt,
                    "error": str(exc),
                }
            )

    pred_df = pd.DataFrame(predictions, columns=PRED_COLUMNS)
    pred_df.to_csv(pred_path, sep="\t", index=False, compression="gzip")
    summary_df = summarize_long_predictions(
        pred_df,
        group_cols=["source_table", "cell_type", "variant_id", "chrom", "pos", "ref", "alt"],
    )
    summary_df.to_csv(summary_path, sep="\t", index=False)
    pd.DataFrame(failures).to_csv(fail_path, sep="\t", index=False)

    print(f"wrote_predictions={pred_path}")
    print(f"wrote_summary={summary_path}")
    print(f"wrote_failures={fail_path}")
    print(f"wrote_track_manifest={track_path}")
    print(f"n_variants={len(rows)} n_prediction_rows={len(pred_df)} n_failures={len(failures)}")


if __name__ == "__main__":
    main()
