#!/usr/bin/env python3
"""Batch-score single variants with Borzoi PyTorch."""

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
        default=os.environ.get("PROJECT_ROOT", ".") + "/prediction_inputs/variant_manifest.tsv",
    )
    ap.add_argument("--source_table", required=True)
    ap.add_argument("--cell_type", required=True)
    ap.add_argument("--shard_index", type=int, required=True)
    ap.add_argument("--num_shards", type=int, required=True)
    ap.add_argument(
        "--outdir",
        default=os.environ.get("PROJECT_ROOT", ".") + "/borzoi_predictions",
    )
    ap.add_argument(
        "--hg38_fa",
        default=os.environ.get("REF_DIR", ".") + "/hg38.p14.fa",
    )
    ap.add_argument("--model", default="johahi/borzoi-replicate-0")
    ap.add_argument("--targets_txt", default="")
    ap.add_argument("--target_mapping_tsv", default=DEFAULT_BORZOI_TARGET_MAPPING_TSV)
    ap.add_argument("--bin_radius", type=int, default=16)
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


def load_targets(source_table: str, cell_type: str, targets_txt: str = "", mapping_tsv: str = "") -> pd.DataFrame:
    text = read_borzoi_targets_text(targets_txt, url=TARGETS_URL)
    targets_df = parse_borzoi_targets(text)
    mapped = select_borzoi_targets_by_mapping(
        targets_df,
        source_table=source_table,
        modalities=["dnase", "h3k"],
        mapping_tsv=mapping_tsv,
    )
    if not mapped.empty:
        return mapped
    return select_borzoi_targets_by_cell_type(targets_df, cell_type)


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
    track_path = outdir / f"{args.source_table}_{args.cell_type}.track_manifest.tsv"

    track_df = load_targets(args.source_table, args.cell_type, args.targets_txt, args.target_mapping_tsv)
    if track_df.empty:
        raise ValueError(f"No Borzoi targets matched cell_type={args.cell_type}")
    track_df.to_csv(track_path, sep="\t", index=False)
    target_idxs = track_df["target_index"].tolist()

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
                    "error": "Borzoi runner currently supports SNVs only; indel recorded as failure",
                }
            )
            continue
        try:
            start0, ref_seq = fetch_window_centered(fa, chrom, pos1, SEQ_LEN)
            offset = (pos1 - 1) - start0
            if ref_seq[offset].upper() != ref:
                raise ValueError(f"Reference mismatch fasta={ref_seq[offset].upper()} expected={ref}")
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

            lo = max(0, SNP_BIN - args.bin_radius)
            hi = min(ref_pred.shape[-1], SNP_BIN + args.bin_radius + 1)
            ref_pool = ref_pred[:, lo:hi].mean(dim=1).cpu().numpy()
            alt_pool = alt_pred[:, lo:hi].mean(dim=1).cpu().numpy()
            delta = np.log1p(alt_pool) - np.log1p(ref_pool)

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
                        "target_index": int(track_row["target_index"]),
                        "target_description": track_row["target_description"],
                        "borzoi_delta_log1p": float(delta[idx]),
                        "interval_start": start0,
                        "interval_end": start0 + SEQ_LEN,
                        "bin_radius": args.bin_radius,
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

    pred_df = pd.DataFrame(predictions)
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
