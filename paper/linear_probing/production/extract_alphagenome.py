#!/usr/bin/env python3
"""PRODUCTION single-variant AlphaGenome extraction.

PRIMARY representation (locked; shared by all track-model extractions):
    - 1bp decoded embedding, 1536-d, post-decoder, pre-task-heads
    - overlap-weighted pooling over the exact 200bp MPRA oligo interval (trivial at 1bp: every base
      gets equal weight 1/200, i.e. ordinary mean -- there is no boundary-bin ambiguity at 1bp)
    - base pretrained checkpoint ONLY (gtca/alphagenome_pytorch) -- never the local MPRA-fine-tuned
      checkpoints_mpra_* directories
    - forward orientation only, no RC/shift augmentation

GPU-side pooling (default, --pooling-device=gpu): model.encode() is unchanged (same checkpoint, same
resolutions=(1,) call, same 1bp representation); only WHERE the overlap-weighted pooling arithmetic
runs differs -- on-GPU immediately after encode(), before the device->host transfer, so only the
small (B, 1536) pooled vector crosses the boundary instead of the full (B, 1536, 131072) embedding.
Profiling showed the full-tensor transfer was ~33% of total AlphaGenome runtime. The GPU and CPU
pooling paths were checked for numerical and downstream equivalence. --pooling-device=cpu
reproduces the original (pre-optimization) path and is kept only for that equivalence check.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pyfaidx
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extraction_common as common  # noqa: E402
import shard_utils  # noqa: E402

AG_SCRIPTS = Path(__file__).resolve().parent  # bundled alphagenome_utils.py
sys.path.insert(0, str(AG_SCRIPTS))
from alphagenome_utils import (  # noqa: E402
    add_alphagenome_repo_to_syspath, one_hot_nlc, resolve_alphagenome_repo, resolve_alphagenome_weights,
)

WINDOW_LEN = 131_072
CENTER_BP = WINDOW_LEN // 2  # 65536
ORGANISM_INDEX = 0
PROGRESS_EVERY = 5000


def load_model(device):
    repo_path = resolve_alphagenome_repo(None)
    weights_path = resolve_alphagenome_weights(None)
    add_alphagenome_repo_to_syspath(repo_path)
    from alphagenome_pytorch import AlphaGenome
    model = AlphaGenome.from_pretrained(str(weights_path), device=device)
    model.eval()
    return model, str(weights_path)


@torch.no_grad()
def encode_and_pool(model, seqs: list[str], device, span: dict, pooling_device: str) -> list[np.ndarray]:
    """model.encode() call is IDENTICAL for both paths (same checkpoint, same representation, same
    resolutions=(1,) call) -- only WHERE the overlap-weighted pooling arithmetic happens differs.

    pooling_device="cpu" (OLD): transfer the full (B, 1536, 131072) embedding to host, then pool
    with the CPU implementation (extraction_common.pool_weighted). This is the ~33%-of-runtime D2H
    transfer the profiling audit flagged.

    pooling_device="gpu" (NEW): pool while the tensor is still on GPU (extraction_common.
    pool_weighted_torch, same oligo coordinates and weights), then transfer only the resulting
    (B, 1536) pooled vector to host.
    """
    x = torch.from_numpy(np.stack([one_hot_nlc(s) for s in seqs])).to(device)
    organism = torch.full((len(seqs),), ORGANISM_INDEX, dtype=torch.long, device=device)
    out = model.encode(x, organism, resolutions=(1,), channels_last=False)["embeddings_1bp"]
    if pooling_device == "gpu":
        pooled = common.pool_weighted_torch(out.float(), span)  # (B, 1536), still on GPU
        return list(pooled.cpu().numpy())
    out_cpu = out.float().cpu().numpy()  # (B, 1536, 131072) -- the expensive full transfer
    return [common.pool_weighted(out_cpu[i], span) for i in range(len(seqs))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["siraj", "abell", "kircher"])
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--pooling-device", choices=["gpu", "cpu"], default="gpu",
                     help="Where the overlap-weighted pooling arithmetic runs. 'gpu' (default, "
                          "production): pool before the device->host transfer, so only the small "
                          "pooled vector crosses the boundary. 'cpu' (legacy): transfer the full "
                          "embedding first, then pool -- kept only for the equivalence test.")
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
    print(f"device={device}  batch_size={args.batch_size}  pooling_device={args.pooling_device}",
          flush=True)

    variants = common.all_qc_pass_variants(args.dataset)
    print(f"{args.dataset}: {len(variants)} unique QC-passing variants", flush=True)

    model, weights_path = load_model(device)
    print(f"loaded AlphaGenome from {weights_path}", flush=True)

    fasta = pyfaidx.Fasta(common.FASTA_PATH, sequence_always_upper=True)
    n_before = len(variants)
    variants = common.drop_variants_without_context(variants, fasta, WINDOW_LEN)
    print(f"{len(variants)}/{n_before} variants fit the {WINDOW_LEN}bp window "
          f"({n_before - len(variants)} dropped, too close to a chromosome end)", flush=True)
    # sharding happens AFTER the chromosome-context drop, so the full drop-adjusted set is identical
    # (and its ordering identical) regardless of how many shards are used -- shard N of 4 always
    # gets the same variants shard N of 4 would get whether run alone or alongside 3 others.
    # --limit is applied BEFORE sharding (deterministically, on the drop-context-filtered set) so
    # "--limit 32 --num-shards 4" means 32 variants total split 4 ways, not 32 per shard.
    if args.limit:
        variants = variants.head(args.limit)
        print(f"--limit applied: {len(variants)} variants (DEBUG ONLY)", flush=True)
    if args.num_shards > 1:
        variants = shard_utils.shard_variants(variants, args.shard_id, args.num_shards)
        print(f"shard {args.shard_id}/{args.num_shards}: {len(variants)} variants", flush=True)

    span = common.oligo_bin_span(CENTER_BP, bin_size=1, crop_offset_bp=0)

    # STREAMING: fetch and encode one batch at a time. Holding every ref/alt sequence for the whole
    # dataset in memory at once would need ~90GB+ for AlphaGenome's window alone (measured) -- only
    # ever keep one batch's raw sequences alive; only the small pooled vectors accumulate.
    t0 = time.perf_counter()
    pooled_ref, pooled_alt = [], []
    n_total = len(variants)
    for chunk_df in common.batched_rows(variants, args.batch_size):
        ref_chunk, alt_chunk = [], []
        for row in chunk_df.itertuples(index=False):
            r, a, c = common.fetch_ref_alt(fasta, row.chrom, int(row.pos), row.ref, row.alt, WINDOW_LEN)
            assert c == CENTER_BP, f"unexpected center {c}"
            ref_chunk.append(r); alt_chunk.append(a)
        pooled_ref.extend(encode_and_pool(model, ref_chunk, device, span, args.pooling_device))
        pooled_alt.extend(encode_and_pool(model, alt_chunk, device, span, args.pooling_device))
        if len(pooled_ref) % PROGRESS_EVERY < args.batch_size:
            elapsed = time.perf_counter() - t0
            print(f"  {len(pooled_ref)}/{n_total}  ({elapsed:.0f}s elapsed)", flush=True)

    elapsed = time.perf_counter() - t0
    delta_z = np.stack(pooled_alt) - np.stack(pooled_ref)

    if args.num_shards > 1:
        out_dir = shard_utils.write_shard_output("alphagenome", variants, delta_z, args.dataset,
                                              args.shard_id, args.num_shards)
        print(f"wrote shard {args.shard_id}/{args.num_shards} ({delta_z.shape[0]} variants) to "
              f"{out_dir} in {elapsed:.0f}s -- run merge_shards.py once all shards finish", flush=True)
    else:
        meta = common.write_shared_format("alphagenome", variants, delta_z, dataset=args.dataset)
        print(f"wrote {len(meta)} metadata rows over {delta_z.shape[0]} unique variants "
              f"in {elapsed:.0f}s ({elapsed / max(1, delta_z.shape[0]):.4f} s/variant)", flush=True)


if __name__ == "__main__":
    main()
