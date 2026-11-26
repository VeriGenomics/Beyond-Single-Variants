#!/usr/bin/env python3
"""Batch-score single variants with enformer-pytorch.

This runner expects an external human target-metadata TSV so we can select
cell-type-matched tracks explicitly. The metadata file should contain:

- `target_index` : integer in [0, 5312]
- at least one descriptive text column such as `description` or `track_name`
"""

from __future__ import annotations

import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pysam
import torch
from enformer_pytorch import Enformer

from variant_prediction_common import filter_tracks_by_cell_type, summarize_long_predictions


SEQ_LEN = 196_608
TARGET_LENGTH = 896
CENTER_BIN = TARGET_LENGTH // 2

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
        default=os.environ.get("PROJECT_ROOT", ".") + "/enformer_predictions",
    )
    ap.add_argument(
        "--hg38_fa",
        default=os.environ.get("REF_DIR", ".") + "/hg38.p14.fa",
    )
    ap.add_argument("--targets_tsv", required=True)
    ap.add_argument("--model_name", default="EleutherAI/enformer-official-rough")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--center_bins", type=int, default=3)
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


def seq_to_indices(seq: str) -> np.ndarray:
    return _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)].astype(np.int64)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    rows = load_shard_rows(args)
    targets = pd.read_csv(args.targets_tsv, sep="\t")
    if "target_index" not in targets.columns:
        if "index" in targets.columns:
            targets = targets.rename(columns={"index": "target_index"})
        else:
            raise ValueError("targets_tsv must contain target_index or index column")
    targets = filter_tracks_by_cell_type(targets, args.cell_type)
    if targets.empty:
        raise ValueError(f"No Enformer targets matched cell_type={args.cell_type}")
    targets = targets.sort_values("target_index").reset_index(drop=True)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    shard_name = f"shard_{args.shard_index:05d}_{args.source_table}_{args.cell_type}"
    pred_path = outdir / f"{shard_name}.predictions.tsv.gz"
    summary_path = outdir / f"{shard_name}.variant_summary.tsv"
    fail_path = outdir / f"{shard_name}.failures.tsv"
    track_path = outdir / f"{args.cell_type}.track_manifest.tsv"
    targets.to_csv(track_path, sep="\t", index=False)

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    model = Enformer.from_pretrained(args.model_name).to(device).eval()
    fa = pysam.FastaFile(args.hg38_fa)
    target_idxs = targets["target_index"].astype(int).tolist()
    half_bins = max(0, args.center_bins // 2)
    lo = max(0, CENTER_BIN - half_bins)
    hi = min(TARGET_LENGTH, CENTER_BIN + half_bins + 1)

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
                    "error": "Enformer runner currently supports SNVs only; indel recorded as failure",
                }
            )
            continue
        try:
            start0, ref_seq = fetch_window_centered(fa, chrom, pos1, SEQ_LEN)
            offset = (pos1 - 1) - start0
            if ref_seq[offset].upper() != ref:
                raise ValueError(f"Reference mismatch fasta={ref_seq[offset].upper()} expected={ref}")
            alt_seq = ref_seq[:offset] + alt + ref_seq[offset + 1 :]

            ref_tensor = torch.from_numpy(seq_to_indices(ref_seq)).unsqueeze(0).to(device)
            alt_tensor = torch.from_numpy(seq_to_indices(alt_seq)).unsqueeze(0).to(device)
            ref_pred = model(ref_tensor)["human"][0, :, target_idxs].float()
            alt_pred = model(alt_tensor)["human"][0, :, target_idxs].float()
            ref_pool = ref_pred[lo:hi, :].mean(dim=0).cpu().numpy()
            alt_pool = alt_pred[lo:hi, :].mean(dim=0).cpu().numpy()
            delta = np.log1p(np.clip(alt_pool, a_min=0, a_max=None)) - np.log1p(
                np.clip(ref_pool, a_min=0, a_max=None)
            )

            for idx, track_row in targets.reset_index(drop=True).iterrows():
                rec = {
                    "source_table": row["source_table"],
                    "cell_type": row["cell_type"],
                    "variant_id": row["variant_id"],
                    "chrom": chrom,
                    "pos": pos1,
                    "ref": ref,
                    "alt": alt,
                    "target_index": int(track_row["target_index"]),
                    "enformer_delta_log1p": float(delta[idx]),
                    "interval_start": start0,
                    "interval_end": start0 + SEQ_LEN,
                    "center_bins": args.center_bins,
                }
                for col, value in track_row.items():
                    if col != "target_index":
                        rec[col] = value
                predictions.append(rec)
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
