#!/usr/bin/env python3
"""PRODUCTION single-variant Enformer extraction.

PRIMARY representation (locked; shared by all track-model extractions):
    - trunk embedding (return_only_embeddings=True), 128bp, 3072-d, post-transformer, pre-heads
    - overlap-weighted pooling over the exact 200bp MPRA oligo interval (2 bins, ~99/101bp overlap)
    - EleutherAI/enformer-official-rough checkpoint
    - forward orientation only, no RC/shift augmentation
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pyfaidx
import torch
from enformer_pytorch import from_pretrained
from enformer_pytorch.data import str_to_one_hot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extraction_common as common  # noqa: E402
import shard_utils  # noqa: E402

SEQUENCE_LENGTH = 196_608
TARGET_LENGTH = 896
BIN_SIZE = 128
CROP_OFFSET_BP = (SEQUENCE_LENGTH - TARGET_LENGTH * BIN_SIZE) // 2  # 40960
CENTER_BP = SEQUENCE_LENGTH // 2  # 98304
PROGRESS_EVERY = 5000


@torch.no_grad()
def encode_batch(model, seqs: list[str], device) -> np.ndarray:
    x = str_to_one_hot(seqs).to(device)
    out = model(x, return_only_embeddings=True)
    if out.ndim == 2:
        out = out.unsqueeze(0)
    arr = out.float().cpu().numpy()
    if arr.shape[1] == TARGET_LENGTH:  # (B, bins, dim) -> (B, dim, bins)
        arr = arr.transpose(0, 2, 1)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["siraj", "abell", "kircher"])
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--limit", type=int, default=None,
                    help="DEBUG ONLY: cap the number of variants -- never use for a real run")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1,
                    help="Compute-partition only -- unrelated to CV fold/locus group/cell type. "
                         "shard_id in [0, num_shards). num_shards=1 (default) writes the final "
                         "shared-schema package directly, same as before sharding existed.")
    args = ap.parse_args()
    if args.num_shards > 1:
        print(f"SHARDED RUN: shard {args.shard_id} of {args.num_shards} "
              f"(compute partition only, no relation to CV folds)", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  batch_size={args.batch_size}", flush=True)

    variants = common.all_qc_pass_variants(args.dataset)
    print(f"{args.dataset}: {len(variants)} unique QC-passing variants", flush=True)

    model = from_pretrained("EleutherAI/enformer-official-rough", use_tf_gamma=False).to(device)
    model.eval()
    print("loaded EleutherAI/enformer-official-rough", flush=True)

    fasta = pyfaidx.Fasta(common.FASTA_PATH, sequence_always_upper=True)
    n_before = len(variants)
    variants = common.drop_variants_without_context(variants, fasta, SEQUENCE_LENGTH)
    print(f"{len(variants)}/{n_before} variants fit the {SEQUENCE_LENGTH}bp window "
          f"({n_before - len(variants)} dropped, too close to a chromosome end)", flush=True)
    # --limit is applied BEFORE sharding (deterministically, on the drop-context-filtered set) so
    # "--limit 32 --num-shards 4" means 32 variants total split 4 ways, not 32 per shard.
    if args.limit:
        variants = variants.head(args.limit)
        print(f"--limit applied: {len(variants)} variants (DEBUG ONLY)", flush=True)
    if args.num_shards > 1:
        variants = shard_utils.shard_variants(variants, args.shard_id, args.num_shards)
        print(f"shard {args.shard_id}/{args.num_shards}: {len(variants)} variants", flush=True)

    span = common.oligo_bin_span(CENTER_BP, bin_size=BIN_SIZE, crop_offset_bp=CROP_OFFSET_BP)

    # STREAMING: fetch and encode one batch at a time -- see extract_alphagenome.py for why (holding
    # every sequence for the whole dataset at once would need ~130GB+ for Enformer's window).
    t0 = time.perf_counter()
    pooled_ref, pooled_alt = [], []
    n_total = len(variants)
    for chunk_df in common.batched_rows(variants, args.batch_size):
        ref_chunk, alt_chunk = [], []
        for row in chunk_df.itertuples(index=False):
            r, a, c = common.fetch_ref_alt(fasta, row.chrom, int(row.pos), row.ref, row.alt, SEQUENCE_LENGTH)
            assert c == CENTER_BP, f"unexpected center {c}"
            ref_chunk.append(r); alt_chunk.append(a)
        enc_ref = encode_batch(model, ref_chunk, device)
        enc_alt = encode_batch(model, alt_chunk, device)
        for i in range(len(ref_chunk)):
            pooled_ref.append(common.pool_weighted(enc_ref[i], span))
            pooled_alt.append(common.pool_weighted(enc_alt[i], span))
        if len(pooled_ref) % PROGRESS_EVERY < args.batch_size:
            elapsed = time.perf_counter() - t0
            print(f"  {len(pooled_ref)}/{n_total}  ({elapsed:.0f}s elapsed)", flush=True)

    elapsed = time.perf_counter() - t0
    delta_z = np.stack(pooled_alt) - np.stack(pooled_ref)

    if args.num_shards > 1:
        out_dir = shard_utils.write_shard_output("enformer", variants, delta_z, args.dataset,
                                              args.shard_id, args.num_shards)
        print(f"wrote shard {args.shard_id}/{args.num_shards} ({delta_z.shape[0]} variants) to "
              f"{out_dir} in {elapsed:.0f}s -- run merge_shards.py once all shards finish", flush=True)
    else:
        meta = common.write_shared_format("enformer", variants, delta_z, dataset=args.dataset)
        print(f"wrote {len(meta)} metadata rows over {delta_z.shape[0]} unique variants "
              f"in {elapsed:.0f}s ({elapsed / max(1, delta_z.shape[0]):.4f} s/variant)", flush=True)


if __name__ == "__main__":
    main()
