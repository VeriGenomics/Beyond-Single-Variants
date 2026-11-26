#!/usr/bin/env python3
"""PRODUCTION pair (four-haplotype) AlphaGenome extraction -- Task 2, single-to-pair transfer.

Mirrors extract_alphagenome.py exactly for model loading/checkpoint/window/representation (see that
file's docstring for the locked single-variant decisions, which all apply unchanged here: base
checkpoint only, 1bp post-decoder embedding, forward orientation only).

Differs from the single-variant script in exactly one way, forced by the data: the pooling window
is NOT a fixed CENTER_BP constant here, because build_pair() centers the fetched window at the
pair's own (left+right)/2, so each pair's own left/right variant offset within that window varies
with inter-variant distance (2-139bp). Pooling is therefore done per-pair on CPU after one batched
GPU encode, rather than the single-variant script's GPU-side pool_weighted_torch (which needs one
shared span per whole batch). At this dataset's scale (thousands of pairs, not ~1.1M rows) the
D2H-transfer cost the GPU-pooling optimization was built to avoid is not the bottleneck here.

Writes RAW pooled z_haplotype vectors (NOT delta_z) -- the pair-transfer algebra in
PROBING_PROTOCOL.yaml sec 8 needs f(z00), f(z10), f(z01), f(z11) individually.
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
import pair_common as pc  # noqa: E402
import extraction_common as common  # noqa: E402

AG_SCRIPTS = Path(__file__).resolve().parent  # bundled alphagenome_utils.py
sys.path.insert(0, str(AG_SCRIPTS))
from alphagenome_utils import (  # noqa: E402
    add_alphagenome_repo_to_syspath, one_hot_nlc, resolve_alphagenome_repo, resolve_alphagenome_weights,
)

WINDOW_LEN = 131_072
ORGANISM_INDEX = 0
HAPLOTYPE_CODES = ["00", "10", "01", "11"]


def load_model(device):
    repo_path = resolve_alphagenome_repo(None)
    weights_path = resolve_alphagenome_weights(None)
    add_alphagenome_repo_to_syspath(repo_path)
    from alphagenome_pytorch import AlphaGenome
    model = AlphaGenome.from_pretrained(str(weights_path), device=device)
    model.eval()
    return model, str(weights_path)


@torch.no_grad()
def encode_batch(model, seqs: list[str], device) -> np.ndarray:
    x = torch.from_numpy(np.stack([one_hot_nlc(s) for s in seqs])).to(device)
    organism = torch.full((len(seqs),), ORGANISM_INDEX, dtype=torch.long, device=device)
    out = model.encode(x, organism, resolutions=(1,), channels_last=False)["embeddings_1bp"]
    return out.float().cpu().numpy()  # (B, 1536, WINDOW_LEN)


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

    model, weights_path = load_model(device)
    print(f"loaded AlphaGenome from {weights_path}", flush=True)

    fasta = pyfaidx.Fasta(common.FASTA_PATH, sequence_always_upper=True)

    t0 = time.perf_counter()
    pooled_by_code = {c: [] for c in HAPLOTYPE_CODES}
    kept_rows = []
    n_skipped = 0
    n_total = len(pairs)

    for start in range(0, n_total, args.batch_size):
        chunk = pairs.iloc[start:start + args.batch_size]
        chunk_haps = []
        chunk_idx_kept = []
        for i, row in chunk.iterrows():
            result = pc.build_haplotypes(fasta, row, WINDOW_LEN)
            if result is None:
                n_skipped += 1
                continue
            chunk_haps.append(result)
            chunk_idx_kept.append(i)

        if not chunk_haps:
            continue

        # one batched encode per haplotype code (4x the row count of this chunk)
        for code in HAPLOTYPE_CODES:
            seqs = [h["sequences"][code] for h in chunk_haps]
            emb = encode_batch(model, seqs, device)  # (b, 1536, WINDOW_LEN)
            for j, h in enumerate(chunk_haps):
                span = pc.pair_oligo_bin_span(h["left0_local"], h["right0_local"], bin_size=1, crop_offset_bp=0)
                pooled_by_code[code].append(common.pool_weighted(emb[j], span))

        kept_rows.extend(pairs.loc[chunk_idx_kept].to_dict("records"))

        if len(kept_rows) and len(kept_rows) % 500 < args.batch_size:
            elapsed = time.perf_counter() - t0
            print(f"  {len(kept_rows)}/{n_total}  ({elapsed:.0f}s elapsed)", flush=True)

    elapsed = time.perf_counter() - t0
    print(f"done: {len(kept_rows)} pairs encoded, {n_skipped} skipped (context/construction failure) "
          f"in {elapsed:.0f}s", flush=True)

    kept_df = pd_from_records(kept_rows)
    z_by_haplotype = {code: np.stack(pooled_by_code[code]) for code in HAPLOTYPE_CODES}
    meta = pc.write_pair_shared_format("alphagenome", args.dataset, kept_df, z_by_haplotype)
    print(f"wrote {len(meta)} pair_metadata rows over {len(kept_df)} pairs", flush=True)


def pd_from_records(records):
    import pandas as pd
    return pd.DataFrame(records)


if __name__ == "__main__":
    main()
