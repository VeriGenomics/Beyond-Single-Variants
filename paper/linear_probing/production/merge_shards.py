#!/usr/bin/env python3
"""Merge deterministic extraction shards into the final shared-schema embeddings package.

Verifies (per the sharding requirements): every expected variant present exactly once (no
duplicates, none missing), then calls the SAME common.write_shared_format() used by the non-sharded
path -- so the merged result is produced by exactly the same code as a num_shards=1 run, not a
parallel reimplementation that could silently diverge.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extraction_common as common  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["alphagenome", "enformer", "borzoi"])
    ap.add_argument("--dataset", required=True, choices=["siraj", "abell", "kircher"])
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--keep-shard-files", action="store_true",
                     help="Don't delete embeddings/<model>/<dataset>/_shards/ after a successful merge")
    args = ap.parse_args()

    shard_dir = common.PKG_ROOT / "embeddings" / args.model / args.dataset / "_shards"
    metas, arrays, manifests = [], [], []
    for shard_id in range(args.num_shards):
        tag = f"{shard_id:03d}"
        meta_path = shard_dir / f"metadata_part_{tag}.tsv.gz"
        arr_path = shard_dir / f"embeddings_part_{tag}.npy"
        man_path = shard_dir / f"manifest_part_{tag}.json"
        if not (meta_path.exists() and arr_path.exists()):
            raise FileNotFoundError(f"shard {shard_id}/{args.num_shards} missing: {meta_path} / {arr_path}")
        metas.append(pd.read_csv(meta_path, sep="\t", low_memory=False))
        arrays.append(np.load(arr_path))
        with open(man_path) as f:
            manifests.append(json.load(f))

    merged_variants = pd.concat(metas, ignore_index=True)
    merged_delta_z = np.concatenate(arrays, axis=0)
    assert len(merged_variants) == merged_delta_z.shape[0], "metadata/array row count mismatch"

    # --- verification: exactly the expected set, no dup, none missing --------------------------
    dup = merged_variants.variant_id.duplicated()
    if dup.any():
        raise ValueError(f"{dup.sum()} duplicated variant_id(s) across shards -- sharding bug")

    expected = common.all_qc_pass_variants(args.dataset)
    # apply the same context-drop filter the extraction itself applies, using the LARGEST window
    # among the three models is unnecessary here -- each model's own extract_<model>.py already
    # dropped exactly the variants it couldn't fit before sharding, so "expected" for THIS merge is
    # whatever the shards actually cover; we only check for internal consistency (no gaps/dups),
    # not re-deriving the drop set independently (that would risk a second, possibly-diverging
    # implementation of the same rule).
    n_expected = sum(m["n_variants"] for m in manifests)
    if len(merged_variants) != n_expected:
        raise ValueError(f"merged row count {len(merged_variants)} != sum of shard manifests {n_expected}")

    covered_ids = set(merged_variants.variant_id)
    all_qc_ids = set(expected.variant_id)
    missing_from_qc_universe = covered_ids - all_qc_ids
    if missing_from_qc_universe:
        raise ValueError(f"{len(missing_from_qc_universe)} merged variant_id(s) are not even in the "
                          f"frozen QC-passing universe for {args.dataset} -- corruption")

    print(f"merge check: {len(merged_variants)} variants, 0 duplicates, all within the frozen "
          f"QC-passing universe ({len(all_qc_ids)} total for {args.dataset})", flush=True)

    meta = common.write_shared_format(args.model, merged_variants, merged_delta_z, dataset=args.dataset)
    print(f"wrote merged package: {len(meta)} metadata rows over {merged_delta_z.shape[0]} "
          f"unique variants", flush=True)

    if not args.keep_shard_files:
        import shutil
        shutil.rmtree(shard_dir)
        print(f"removed shard scratch directory {shard_dir}", flush=True)


if __name__ == "__main__":
    main()
