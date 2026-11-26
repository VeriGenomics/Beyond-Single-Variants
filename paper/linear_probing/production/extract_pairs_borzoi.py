#!/usr/bin/env python3
"""PRODUCTION pair (four-haplotype) Borzoi extraction -- Task 2, single-to-pair transfer.

Mirrors extract_borzoi.py exactly for model/window/fold/representation decisions (fold 0 only,
johahi/borzoi-replicate-0). See extract_pairs_alphagenome.py's docstring for why pooling here is
per-pair on CPU rather than a single shared span.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyfaidx
import torch
from borzoi_pytorch import Borzoi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pair_common as pc  # noqa: E402
import extraction_common as common  # noqa: E402

WINDOW_LEN = 524_288
FOLD_ID = "johahi/borzoi-replicate-0"
BIN_SIZE = 32
HAPLOTYPE_CODES = ["00", "10", "01", "11"]

_LUT = np.zeros(256, dtype=np.int8) - 1
for i, base in enumerate("ACGT"):
    _LUT[ord(base)] = i


def one_hot_ncl(seq: str) -> np.ndarray:
    b = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    idx = _LUT[b]
    x = np.zeros((4, idx.shape[0]), dtype=np.float32)
    m = idx >= 0
    x[idx[m], np.arange(idx.shape[0])[m]] = 1.0
    return x


@torch.no_grad()
def encode_batch(model, seqs: list[str], device) -> np.ndarray:
    x = torch.from_numpy(np.stack([one_hot_ncl(s) for s in seqs])).to(device)
    _, emb = model(x, return_embeddings=True)
    return emb.float().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["siraj", "abell"])
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--limit", type=int, default=None, help="DEBUG ONLY")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  batch_size={args.batch_size}  dataset={args.dataset}", flush=True)

    pairs = pc.load_pair_ground_truth(args.dataset)
    n_before_snv = len(pairs)
    pairs = pc.filter_snv_pairs(pairs)
    print(f"{n_before_snv} pairs -> {len(pairs)} both-SNV pairs", flush=True)
    pairs = pc.attach_group_fold(pairs, args.dataset)
    pairs = pairs.loc[pairs["group_fold_available"]].reset_index(drop=True)
    print(f"{len(pairs)} pairs with resolved group/fold", flush=True)

    if args.limit:
        pairs = pairs.head(args.limit)
        print(f"--limit applied: {len(pairs)} pairs (DEBUG ONLY)", flush=True)

    model = Borzoi.from_pretrained(FOLD_ID).to(device)
    model.eval()
    print(f"loaded Borzoi {FOLD_ID}", flush=True)

    dummy_emb = encode_batch(model, ["A" * WINDOW_LEN], device)
    n_bins = dummy_emb.shape[2]
    crop_offset_bp = (WINDOW_LEN - n_bins * BIN_SIZE) // 2
    print(f"empirical: n_bins={n_bins} dim={dummy_emb.shape[1]} crop_offset_bp={crop_offset_bp}", flush=True)

    fasta = pyfaidx.Fasta(common.FASTA_PATH, sequence_always_upper=True)

    t0 = time.perf_counter()
    pooled_by_code = {c: [] for c in HAPLOTYPE_CODES}
    kept_rows = []
    n_skipped = 0
    n_total = len(pairs)

    for start in range(0, n_total, args.batch_size):
        chunk = pairs.iloc[start:start + args.batch_size]
        chunk_haps, chunk_idx_kept = [], []
        for i, row in chunk.iterrows():
            result = pc.build_haplotypes(fasta, row, WINDOW_LEN)
            if result is None:
                n_skipped += 1
                continue
            chunk_haps.append(result)
            chunk_idx_kept.append(i)
        if not chunk_haps:
            continue

        for code in HAPLOTYPE_CODES:
            seqs = [h["sequences"][code] for h in chunk_haps]
            enc = encode_batch(model, seqs, device)
            for j, h in enumerate(chunk_haps):
                span = pc.pair_oligo_bin_span(h["left0_local"], h["right0_local"], bin_size=BIN_SIZE,
                                              crop_offset_bp=crop_offset_bp)
                pooled_by_code[code].append(common.pool_weighted(enc[j], span))

        kept_rows.extend(pairs.loc[chunk_idx_kept].to_dict("records"))
        if len(kept_rows) and len(kept_rows) % 500 < args.batch_size:
            elapsed = time.perf_counter() - t0
            print(f"  {len(kept_rows)}/{n_total}  ({elapsed:.0f}s elapsed)", flush=True)

    elapsed = time.perf_counter() - t0
    print(f"done: {len(kept_rows)} pairs encoded, {n_skipped} skipped in {elapsed:.0f}s", flush=True)

    kept_df = pd.DataFrame(kept_rows)
    z_by_haplotype = {code: np.stack(pooled_by_code[code]) for code in HAPLOTYPE_CODES}
    meta = pc.write_pair_shared_format("borzoi", args.dataset, kept_df, z_by_haplotype)
    print(f"wrote {len(meta)} pair_metadata rows over {len(kept_df)} pairs", flush=True)


if __name__ == "__main__":
    main()
