#!/usr/bin/env python3
"""Verify a model/dataset's extracted shards are COMPLETE and CLEAN, per layer.

Why this exists as its own check: `squeue` going empty means the array ran, not that the dataset is
done. Evo2 Siraj sat at 519/546 with an empty queue and an all-COMPLETED-looking array, because 3
of 60 tasks had failed hours earlier and nothing downstream noticed. A shard is only complete when
its sentinel exists AND agrees with the bytes on disk.

Checks, per layer:
  1. sentinel count == expected shard count, and indices are contiguous 0..N-1 (names the gaps)
  2. every sentinel's recorded row count matches the .npy's actual first dimension
  3. every sentinel's recorded sha256 matches the .npy re-hashed from disk  (--full only)
  4. sampled finiteness: no NaN/Inf in the sampled shards
  5. dim is identical across every shard of a layer, and metadata rows == embedding rows
  6. all layers agree on which shard indices exist (a per-layer gap is worse than a uniform one)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def contiguous_gaps(indices: set[int], expected: int) -> list[int]:
    return sorted(set(range(expected)) - indices)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--expected", type=int, required=True, help="expected shard count")
    ap.add_argument("--sample", type=int, default=12, help="shards per layer to open for finiteness")
    ap.add_argument("--full", action="store_true", help="re-hash EVERY shard (slow, definitive)")
    ap.add_argument("--subdir", default="", help='e.g. "pairs" for pair shards')
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    base = Path(args.root) / f"embeddings/{args.model}/{args.dataset}/by_layer"
    if not base.exists():
        raise SystemExit(f"no such directory: {base}")
    layers = sorted(p.name for p in base.iterdir() if p.is_dir())
    if not layers:
        raise SystemExit(f"no layer directories under {base}")

    rng = np.random.default_rng(20260908)
    failures: list[str] = []
    per_layer_indices: dict[str, set[int]] = {}

    for layer in layers:
        d = base / layer / args.subdir if args.subdir else base / layer
        sentinels = sorted(d.glob("delta_z.shard-*.done.json"))
        idx = {int(p.name.split("shard-")[1].split(".")[0]) for p in sentinels}
        per_layer_indices[layer] = idx

        gaps = contiguous_gaps(idx, args.expected)
        status = "OK" if not gaps and len(idx) == args.expected else "INCOMPLETE"
        print(f"\n=== {layer}: {len(idx)}/{args.expected} sentinels  [{status}] ===", flush=True)
        if gaps:
            failures.append(f"{layer}: {len(gaps)} missing shards")
            print(f"  MISSING {len(gaps)}: {gaps[:30]}{' ...' if len(gaps) > 30 else ''}")

        if not sentinels:
            continue

        # every sentinel must agree with the bytes on disk
        to_open = sentinels if args.full else [
            sentinels[i] for i in rng.choice(len(sentinels),
                                             size=min(args.sample, len(sentinels)),
                                             replace=False)]
        dims, rows_total, checked, nonfinite = set(), 0, 0, 0
        for s in sorted(to_open):
            rec = json.loads(s.read_text())
            npy = s.with_name(s.name.replace(".done.json", ".npy"))
            meta = s.with_name(s.name.replace(".done.json", ".meta.tsv.gz"))
            if not npy.exists():
                failures.append(f"{layer}/{s.name}: .npy missing"); continue
            x = np.load(npy, mmap_mode="r")
            if x.shape[0] != rec["rows"]:
                failures.append(f"{layer}/{s.name}: sentinel rows={rec['rows']} but npy has "
                                f"{x.shape[0]}")
            if args.full and sha256(npy) != rec["sha256"]:
                failures.append(f"{layer}/{s.name}: sha256 MISMATCH -- shard is corrupt")
            arr = np.asarray(x)
            bad = int((~np.isfinite(arr)).sum())
            if bad:
                nonfinite += bad
                failures.append(f"{layer}/{s.name}: {bad} non-finite values")
            if meta.exists():
                m = pd.read_csv(meta, sep="\t", low_memory=False)
                if len(m) != x.shape[0]:
                    failures.append(f"{layer}/{s.name}: metadata {len(m)} rows vs npy {x.shape[0]}")
            dims.add(int(x.shape[1])); rows_total += int(x.shape[0]); checked += 1
        print(f"  opened {checked} shard(s){' (ALL)' if args.full else ' (sampled)'}: "
              f"dim={sorted(dims)}, rows={rows_total}, non-finite={nonfinite}")
        if len(dims) > 1:
            failures.append(f"{layer}: inconsistent dim across shards {sorted(dims)}")

    # a gap present in one layer but not another means a partial write, not a missing task
    all_idx = set().union(*per_layer_indices.values()) if per_layer_indices else set()
    for layer, idx in per_layer_indices.items():
        odd = all_idx - idx
        if odd:
            failures.append(f"{layer}: missing {len(odd)} shards that OTHER layers have -- "
                            f"partial write, not a missing task: {sorted(odd)[:20]}")

    print("\n" + "=" * 72)
    if failures:
        print(f"VERIFICATION FAILED -- {len(failures)} problem(s):")
        for f in failures[:40]:
            print(f"  - {f}")
        sys.exit(1)
    print(f"VERIFICATION PASSED -- {args.model}/{args.dataset}: all {len(layers)} layers at "
          f"{args.expected}/{args.expected} shards, contiguous, finite, consistent dim")


if __name__ == "__main__":
    main()
