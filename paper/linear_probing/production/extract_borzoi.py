#!/usr/bin/env python3
"""PRODUCTION single-variant Borzoi extraction.

PRIMARY representation (locked; shared by all track-model extractions):
    - trunk embedding (return_embeddings=True / get_embs_after_crop), 32bp, 1920-d, post-upsampling,
      pre-final-conv/heads
    - FOLD 0 ONLY (johahi/borzoi-replicate-0) -- never averaged with the other 3 replicates. The
      4-fold prediction ensemble (average held-out PREDICTIONS, never embeddings) is a documented
      SECONDARY analysis, not run here.
    - overlap-weighted pooling over the exact 200bp MPRA oligo interval (8 bins, 6 full + 2 partial)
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
from borzoi_pytorch import Borzoi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extraction_common as common  # noqa: E402
import shard_utils  # noqa: E402

WINDOW_LEN = 524_288
CENTER_BP = WINDOW_LEN // 2  # 262144
FOLD_ID = "johahi/borzoi-replicate-0"
BIN_SIZE = 32
PROGRESS_EVERY = 5000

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

    model = Borzoi.from_pretrained(FOLD_ID).to(device)
    model.eval()
    print(f"loaded Borzoi {FOLD_ID}", flush=True)

    dummy_emb = encode_batch(model, ["A" * WINDOW_LEN], device)
    n_bins = dummy_emb.shape[2]
    crop_offset_bp = (WINDOW_LEN - n_bins * BIN_SIZE) // 2
    print(f"empirical: n_bins={n_bins} dim={dummy_emb.shape[1]} crop_offset_bp={crop_offset_bp}",
          flush=True)
    span = common.oligo_bin_span(CENTER_BP, bin_size=BIN_SIZE, crop_offset_bp=crop_offset_bp)

    fasta = pyfaidx.Fasta(common.FASTA_PATH, sequence_always_upper=True)
    n_before = len(variants)
    variants = common.drop_variants_without_context(variants, fasta, WINDOW_LEN)
    print(f"{len(variants)}/{n_before} variants fit the {WINDOW_LEN}bp window "
          f"({n_before - len(variants)} dropped, too close to a chromosome end)", flush=True)
    # --limit is applied BEFORE sharding (deterministically, on the drop-context-filtered set) so
    # "--limit 32 --num-shards 4" means 32 variants total split 4 ways, not 32 per shard.
    if args.limit:
        variants = variants.head(args.limit)
        print(f"--limit applied: {len(variants)} variants (DEBUG ONLY)", flush=True)
    if args.num_shards > 1:
        variants = shard_utils.shard_variants(variants, args.shard_id, args.num_shards)
        print(f"shard {args.shard_id}/{args.num_shards}: {len(variants)} variants", flush=True)

    # STREAMING: fetch and encode one batch at a time -- see extract_alphagenome.py for why (holding
    # every sequence for the whole dataset at once would need ~350GB+ for Borzoi's 524,288bp window).
    t0 = time.perf_counter()
    pooled_ref, pooled_alt = [], []
    n_total = len(variants)
    for chunk_df in common.batched_rows(variants, args.batch_size):
        ref_chunk, alt_chunk = [], []
        for row in chunk_df.itertuples(index=False):
            r, a, c = common.fetch_ref_alt(fasta, row.chrom, int(row.pos), row.ref, row.alt, WINDOW_LEN)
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
        out_dir = shard_utils.write_shard_output("borzoi", variants, delta_z, args.dataset,
                                              args.shard_id, args.num_shards)
        print(f"wrote shard {args.shard_id}/{args.num_shards} ({delta_z.shape[0]} variants) to "
              f"{out_dir} in {elapsed:.0f}s -- run merge_shards.py once all shards finish", flush=True)
    else:
        meta = common.write_shared_format("borzoi", variants, delta_z, dataset=args.dataset)
        print(f"wrote {len(meta)} metadata rows over {delta_z.shape[0]} unique variants "
              f"in {elapsed:.0f}s ({elapsed / max(1, delta_z.shape[0]):.4f} s/variant)", flush=True)


if __name__ == "__main__":
    main()
