"""Deterministic compute-sharding for production extraction. Production-only; sits below the
canonical embedding-format boundary -- sharding is a COMPUTE partition only and has nothing to do
with CV fold, locus group, or cell type (those are decided later, downstream of merge, by the
frozen split manifest and run_linear_probe.py)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from extraction_common import PKG_ROOT


def contiguous_shard_slice(n: int, shard_id: int, num_shards: int) -> tuple[int, int]:
    """Deterministic contiguous block [start, end) for `shard_id` of `num_shards` over `n` items.
    Every item in exactly one shard, none omitted, restarting reproduces the same assignment."""
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"invalid shard_id={shard_id} for num_shards={num_shards}")
    shard_size = -(-n // num_shards)  # ceil
    start = shard_id * shard_size
    end = min(n, start + shard_size)
    return start, end


def shard_variants(variants: pd.DataFrame, shard_id: int, num_shards: int) -> pd.DataFrame:
    """Deterministic per-shard slice of a variant table, sorted by variant_id purely so the
    assignment is stable and reproducible across separate job submissions."""
    ordered = variants.sort_values("variant_id").reset_index(drop=True)
    start, end = contiguous_shard_slice(len(ordered), shard_id, num_shards)
    return ordered.iloc[start:end].reset_index(drop=True)


def write_shard_output(model_name: str, variants_shard: pd.DataFrame, delta_z_shard,
                        dataset: str, shard_id: int, num_shards: int) -> Path:
    """Write one shard's raw output (embeddings_part_XXX.npy, metadata_part_XXX.tsv.gz,
    manifest_part_XXX.json) -- NOT yet the final shared-schema package. merge_shards.py combines
    every shard and only then calls extraction_common.write_shared_format, so the merged result is
    produced by exactly the same code path as a non-sharded (num_shards=1) run."""
    out_dir = PKG_ROOT / "embeddings" / model_name / dataset / "_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{shard_id:03d}"
    np.save(out_dir / f"embeddings_part_{tag}.npy", np.asarray(delta_z_shard, dtype=np.float32))
    variants_shard[["variant_id", "group_id", "fold", "ref", "alt"]].to_csv(
        out_dir / f"metadata_part_{tag}.tsv.gz", sep="\t", index=False, compression="gzip")
    manifest = {"model": model_name, "dataset": dataset, "shard_id": shard_id, "num_shards": num_shards,
                "n_variants": len(variants_shard),
                "first_variant_id": variants_shard.variant_id.iloc[0] if len(variants_shard) else None,
                "last_variant_id": variants_shard.variant_id.iloc[-1] if len(variants_shard) else None}
    with open(out_dir / f"manifest_part_{tag}.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return out_dir
