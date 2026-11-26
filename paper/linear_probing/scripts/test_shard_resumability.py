#!/usr/bin/env python3
"""Prove the shard contract rejects every flavour of partial write.

A resumable pipeline is only as good as its definition of "done". The dangerous case is not a
missing file -- that is obvious -- but a shard that LOOKS complete: the .npy exists, loads, and has
a plausible shape, because a job died partway through writing it. Adopting such a shard silently
poisons the feature matrix with no error downstream.

A GPU node died at first CUDA allocation twice during the pilots, so mid-run death is an
observed failure mode, not a hypothetical.
"""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "lib"))
from extract_representations import shard_is_complete, shard_paths, write_shard  # noqa: E402

ROOT = HERE.parent
SCRATCH = ROOT / "tmp" / "shardtest"
RESULTS = []

def check(name, passed, detail=""):
    RESULTS.append((name, bool(passed), detail))
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))

def fresh():
    if SCRATCH.exists(): shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True)
    return SCRATCH

def fixture(directory, idx=0, n=8, dim=4):
    vecs = np.arange(n * dim, dtype=np.float32).reshape(n, dim)
    meta = pd.DataFrame({"variant_id": [f"chr1:{i}:A:G" for i in range(n)],
                         "embedding_row": np.arange(n)})
    return write_shard(directory, idx, vecs, meta), vecs

d = fresh()
rec, vecs = fixture(d)
check("a completed shard verifies as complete", shard_is_complete(d, 0), f"sha {rec['sha256'][:12]}")

arr_p, meta_p, done_p = shard_paths(d, 0)

# 1. sentinel missing (job died after the array landed, before the sentinel)
done_p.rename(done_p.with_suffix(".stashed"))
check("array present but sentinel missing -> NOT complete", not shard_is_complete(d, 0))
done_p.with_suffix(".stashed").rename(done_p)
check("restoring the sentinel makes it complete again", shard_is_complete(d, 0))

# 2. truncated array that still loads -- the dangerous case
np.save(arr_p, vecs[:3])
check("truncated-but-loadable array -> NOT complete (row count disagrees)",
      not shard_is_complete(d, 0), "3 rows on disk vs 8 in sentinel")

# 3. same row count, different contents: only the hash can catch this
np.save(arr_p, np.zeros_like(vecs))
check("same shape but different bytes -> NOT complete (sha256 disagrees)",
      not shard_is_complete(d, 0))

# 4. corrupt sentinel
d = fresh(); fixture(d)
shard_paths(d, 0)[2].write_text("{not json")
check("unparseable sentinel -> NOT complete", not shard_is_complete(d, 0))

# 5. meta missing
d = fresh(); fixture(d)
shard_paths(d, 0)[1].unlink()
check("metadata missing -> NOT complete", not shard_is_complete(d, 0))

# 6. a stray .tmp must never be mistaken for a shard
d = fresh(); fixture(d, idx=1)
(d / "delta_z.shard-0002.npy.tmp").write_bytes(b"garbage")
check("stray .tmp file is not counted as a shard", not shard_is_complete(d, 2))
check("unrelated complete shard is unaffected", shard_is_complete(d, 1))

# 7. recovery is byte-identical to an uninterrupted write
d = fresh()
rec_a, vecs_a = fixture(d)
sha_a = rec_a["sha256"]
arr_p, meta_p, done_p = shard_paths(d, 0)
np.save(arr_p, vecs_a[:2]); done_p.unlink()          # simulate a death mid-write
check("damaged shard is detected before reuse", not shard_is_complete(d, 0))
rec_b, _ = fixture(d)                                 # recompute
check("recomputed shard is byte-identical to the original", rec_b["sha256"] == sha_a,
      f"{sha_a[:12]} == {rec_b['sha256'][:12]}")
check("recomputed shard verifies as complete", shard_is_complete(d, 0))

# 8. no .tmp files survive a successful write
leftovers = list(d.glob("*.tmp"))
check("no .tmp files left behind after a successful write", not leftovers, str(leftovers))

shutil.rmtree(SCRATCH, ignore_errors=True)
bad = [n for n, p, _ in RESULTS if not p]
print(f"\n{len(RESULTS)-len(bad)}/{len(RESULTS)} checks passed")
if bad:
    for n in bad: print("  FAILED:", n)
    sys.exit(1)
print("SHARD CONTRACT HOLDS")
