#!/usr/bin/env python3
"""PRODUCTION pair (four-haplotype) Enformer extraction -- Task 2, single-to-pair transfer.

Mirrors extract_enformer.py exactly for model/window/representation/crop decisions. See
extract_pairs_alphagenome.py's docstring for why pooling here is per-pair on CPU rather than the
single-variant script's shared-span pooling: build_pair() centers the window on each pair's own
midpoint, so the pooling span varies per pair (crop_offset_bp is a model constant; the span's
absolute position is not).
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
from enformer_pytorch import from_pretrained
from enformer_pytorch.data import str_to_one_hot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pair_common as pc  # noqa: E402
import extraction_common as common  # noqa: E402

SEQUENCE_LENGTH = 196_608
TARGET_LENGTH = 896
BIN_SIZE = 128
CROP_OFFSET_BP = (SEQUENCE_LENGTH - TARGET_LENGTH * BIN_SIZE) // 2  # 40960
HAPLOTYPE_CODES = ["00", "10", "01", "11"]


@torch.no_grad()
def encode_batch(model, seqs: list[str], device) -> np.ndarray:
    x = str_to_one_hot(seqs).to(device)
    out = model(x, return_only_embeddings=True)
    if out.ndim == 2:
        out = out.unsqueeze(0)
    arr = out.float().cpu().numpy()
    if arr.shape[1] == TARGET_LENGTH:
        arr = arr.transpose(0, 2, 1)
    return arr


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

    model = from_pretrained("EleutherAI/enformer-official-rough", use_tf_gamma=False).to(device)
    model.eval()
    print("loaded EleutherAI/enformer-official-rough", flush=True)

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
            result = pc.build_haplotypes(fasta, row, SEQUENCE_LENGTH)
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
                                              crop_offset_bp=CROP_OFFSET_BP)
                pooled_by_code[code].append(common.pool_weighted(enc[j], span))

        kept_rows.extend(pairs.loc[chunk_idx_kept].to_dict("records"))
        if len(kept_rows) and len(kept_rows) % 500 < args.batch_size:
            elapsed = time.perf_counter() - t0
            print(f"  {len(kept_rows)}/{n_total}  ({elapsed:.0f}s elapsed)", flush=True)

    elapsed = time.perf_counter() - t0
    print(f"done: {len(kept_rows)} pairs encoded, {n_skipped} skipped in {elapsed:.0f}s", flush=True)

    kept_df = pd.DataFrame(kept_rows)
    z_by_haplotype = {code: np.stack(pooled_by_code[code]) for code in HAPLOTYPE_CODES}
    meta = pc.write_pair_shared_format("enformer", args.dataset, kept_df, z_by_haplotype)
    print(f"wrote {len(meta)} pair_metadata rows over {len(kept_df)} pairs", flush=True)


if __name__ == "__main__":
    main()
