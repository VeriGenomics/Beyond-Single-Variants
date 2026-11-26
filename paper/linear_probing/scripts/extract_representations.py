#!/usr/bin/env python3
"""Extract frozen delta_z representations into shards, atomically and resumably.

MULTI-LAYER LAYOUT
    Each requested layer gets its own self-contained directory:

        embeddings/<model>/<dataset>/by_layer/<layer>/

    holding exactly the same shard format as a single-layer run. Every such directory is therefore
    independently valid against validate_embedding_format.py and directly usable as
    run_linear_probe.py --embedding-dir, with no change to either script. Layers are deliberately
    NOT collapsed into one 3-D array: both scripts assume a (rows, dim) contract, and breaking it to
    save files would force edits to the shared probe, which must stay untouched.

    All requested layers are captured in the SAME forward pass, so a six-layer sweep costs
    essentially one extraction, not six.

Writes, per shard, into each layer directory:
    delta_z.shard-XXXX.npy           float32 (rows, dim)
    delta_z.shard-XXXX.meta.tsv.gz   the shared Part 4 schema for those rows
    delta_z.shard-XXXX.done.json     written ONLY after both of the above are durable

RESUMABILITY CONTRACT
    A shard counts as complete only when its ``.done.json`` exists AND records a row count and a
    sha256 that match the array on disk. Anything else -- missing sentinel, mismatched hash, stray
    ``.tmp`` file -- is treated as absent and recomputed from scratch. This is deliberately stricter
    than "the .npy exists": a job killed mid-write leaves a plausible-looking but truncated array,
    and silently adopting it would poison the feature matrix with no error anywhere downstream.

    Motivation is not hypothetical. A GPU node died at first CUDA allocation twice during
    the pilots, so mid-run death is an observed failure mode, not a theoretical one. ``scripts/test_shard_resumability.py`` kills a run mid-shard and asserts
    recovery is byte-identical to an uninterrupted run.

Model weights are frozen throughout; nothing here trains.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

from io_utils import sha256_file  # noqa: E402
from path_safety import PROJECT_ROOT, validate_write_path  # noqa: E402
from representations import Evo2Backend, Item, NTBackend, delta_z  # noqa: E402
from sequence_utils import fetch_single, substitute_snv  # noqa: E402

# Site-specific paths come from scripts/lib/site_config.py, which resolves them from
# environment variables.
import site_config  # noqa: E402

HIST = site_config.source_data_root()
FASTA = site_config.reference_fasta(required=False)
EVO2_CHECKPOINT = site_config.evo2_checkpoint(required=False)
NT_CHECKPOINT = site_config.nt_checkpoint(required=False)

ACGT = frozenset("ACGT")

SINGLE_COLUMNS = [
    "variant_id", "cell_type_if_relevant", "group_id", "fold", "ref", "alt",
    "experimental_effect", "qc_pass", "embedding_file", "embedding_row",
]


def build_backend(model: str):
    if model == "nt":
        return NTBackend(str(site_config.nt_checkpoint()))
    if model == "evo2":
        return Evo2Backend("evo2_7b", local_path=str(site_config.evo2_checkpoint()))  # bf16
    raise ValueError(model)


def layer_directory(root: Path, model: str, dataset: str, layer: str) -> Path:
    """One self-contained directory per layer. '/' in a layer name would nest unexpectedly."""
    safe = layer.replace("/", "_")
    return root / f"embeddings/{model}/{dataset}/by_layer/{safe}"


def shard_paths(directory: Path, index: int) -> tuple[Path, Path, Path]:
    stem = f"delta_z.shard-{index:04d}"
    return (directory / f"{stem}.npy",
            directory / f"{stem}.meta.tsv.gz",
            directory / f"{stem}.done.json")


def shard_is_complete(directory: Path, index: int) -> bool:
    """A shard is complete only if its sentinel agrees with the bytes actually on disk."""
    array_path, meta_path, done_path = shard_paths(directory, index)
    if not (done_path.exists() and array_path.exists() and meta_path.exists()):
        return False
    try:
        record = json.loads(done_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    try:
        array = np.load(array_path, mmap_mode="r")
    except Exception:  # noqa: BLE001 - a truncated array must read as incomplete, not crash
        return False
    if array.shape[0] != record.get("rows") or str(array.dtype) != "float32":
        return False
    # the hash is what makes a truncated-but-loadable array fail rather than pass
    return sha256_file(array_path) == record.get("sha256")


def write_shard(directory: Path, index: int, vectors: np.ndarray, meta: pd.DataFrame) -> dict:
    """Temp-then-rename both payloads, fsync, and only then drop the sentinel."""
    array_path, meta_path, done_path = shard_paths(directory, index)
    for p in (array_path, meta_path, done_path):
        validate_write_path(p)

    tmp_array = array_path.with_suffix(array_path.suffix + ".tmp")
    tmp_meta = meta_path.with_suffix(meta_path.suffix + ".tmp")
    try:
        with open(tmp_array, "wb") as fh:
            np.save(fh, vectors.astype(np.float32, copy=False))
            fh.flush()
            os.fsync(fh.fileno())
        meta.to_csv(tmp_meta, sep="\t", index=False, compression="gzip")
        with open(tmp_meta, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_array, array_path)
        os.replace(tmp_meta, meta_path)
    finally:
        for p in (tmp_array, tmp_meta):
            if p.exists():
                p.unlink()

    record = {"shard": index, "rows": int(vectors.shape[0]), "dim": int(vectors.shape[1]),
              "sha256": sha256_file(array_path), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                             time.gmtime())}
    tmp_done = done_path.with_suffix(".tmp")
    tmp_done.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_done, done_path)   # sentinel last: its presence means everything else is durable
    return record


def load_targets(root: Path, dataset: str) -> pd.DataFrame:
    labels = pd.read_csv(root / f"labels/{dataset}_single_labels.tsv.gz", sep="\t", low_memory=False)
    splits = pd.read_csv(root / f"splits/{dataset}_probe_folds.tsv", sep="\t", low_memory=False)
    usable = labels.loc[labels.qc_pass].copy()
    # one sequence per variant: the frozen representation does not depend on cell type, so Siraj's
    # five cell-type rows share a single embedding row (cell specificity enters via the probe)
    variants = (usable[["variant_id", "chrom", "pos", "ref", "alt"]]
                .drop_duplicates("variant_id")
                .merge(splits[["variant_id", "locus_group", "fold"]], on="variant_id", how="left")
                .sort_values("variant_id")
                .reset_index(drop=True))
    if variants.locus_group.isna().any():
        missing = variants.loc[variants.locus_group.isna(), "variant_id"].head(3).tolist()
        raise SystemExit(f"variants absent from the frozen split manifest: {missing} -- folds are "
                         "frozen and must never be invented here")
    return variants


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=["nt", "evo2"])
    parser.add_argument("--dataset", required=True, choices=["siraj", "abell", "kircher"])
    parser.add_argument("--layers", required=True,
                        help="comma-separated; all captured in one forward pass")
    parser.add_argument("--shard-size", type=int, default=512)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="first N variants only (pilot runs)")
    parser.add_argument("--shards", default="", help="comma list of shard indices to do")
    parser.add_argument("--shard-select", default="",
                        help="'i/N' for Slurm arrays: this task takes every Nth shard starting at "
                             "i. Strided rather than contiguous so a slow region of the genome is "
                             "spread across tasks instead of stalling one of them.")
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--fail-after-rows", type=int, default=0,
                        help="testing only: abort mid-shard after N rows, to exercise recovery")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    layers = [x for x in args.layers.split(",") if x]
    directories = {l: layer_directory(root, args.model, args.dataset, l) for l in layers}
    for d in directories.values():
        d.mkdir(parents=True, exist_ok=True)

    variants = load_targets(root, args.dataset)
    if args.limit:
        variants = variants.head(args.limit)
    n_shards = (len(variants) + args.shard_size - 1) // args.shard_size
    if args.shards:
        wanted = [int(x) for x in args.shards.split(",") if x != ""]
    elif args.shard_select:
        i, n = (int(x) for x in args.shard_select.split("/"))
        if not 0 <= i < n:
            raise SystemExit(f"--shard-select index {i} out of range for {n} tasks")
        wanted = list(range(i, n_shards, n))
    else:
        wanted = list(range(n_shards))
    print(f"{args.model}/{args.dataset}: {len(variants)} variants, {n_shards} shards of "
          f"{args.shard_size}, {len(layers)} layers ({', '.join(layers)}); "
          f"this job handles {len(wanted)} shard(s)", flush=True)

    # a shard is outstanding if ANY layer is missing it; since all layers come from one forward
    # pass, recomputing rewrites every layer for that shard (identical bytes, so idempotent)
    todo = [i for i in wanted
            if not all(shard_is_complete(d, i) for d in directories.values())]
    skipped = len(wanted) - len(todo)
    print(f"resume: {skipped} shard(s) already complete and verified, {len(todo)} to compute",
          flush=True)
    if not todo:
        print("nothing to do", flush=True)
        return

    from pyfaidx import Fasta
    fasta_path = site_config.reference_fasta()          # fails here with a clear message if unset
    backend = build_backend(args.model)
    fasta = Fasta(str(fasta_path), as_raw=True, sequence_always_upper=True)
    context = backend.CONTEXT
    phase = NTBackend.PHASE if args.model == "nt" else None

    for shard in todo:
        chunk = variants.iloc[shard * args.shard_size:(shard + 1) * args.shard_size]
        started = time.time()
        rows = []
        vectors = {l: [] for l in layers}
        skipped: list[dict] = []
        for n, row in enumerate(chunk.itertuples(index=False)):
            if args.fail_after_rows and n >= args.fail_after_rows:
                # deliberate mid-shard death, to prove recovery rather than assume it
                print(f"TEST ABORT mid-shard {shard} after {n} rows", flush=True)
                os._exit(137)
            try:
                ref_seq, centre, _ = fetch_single(fasta, row.chrom, int(row.pos), row.ref,
                                                  context, nt_phase=phase)
                alt_seq = substitute_snv(ref_seq, centre, row.ref, row.alt)
            except ValueError as exc:
                skipped.append({"variant_id": row.variant_id, "reason": str(exc)})
                continue

            # A context containing N (assembly gap, masked region) is not tokenisable to NT's fixed
            # 2048-token length -- the tokenizer falls back to per-character tokens and the sequence
            # balloons (observed: 4393 tokens). Detected here and skipped with a recorded reason, so
            # one unembeddable variant cannot abort a task with hours of work queued behind it.
            # These variants are legitimately outside this model's population; the cross-model
            # intersection step is what reconciles differing coverage between models.
            if set(ref_seq) - ACGT:
                skipped.append({"variant_id": row.variant_id,
                                "reason": f"non_ACGT_in_context:{''.join(sorted(set(ref_seq)-ACGT))}"})
                continue
            try:
                z_ref = backend.embed([Item(ref_seq, centre)], layers)
                z_alt = backend.embed([Item(alt_seq, centre)], layers)
            except ValueError as exc:
                skipped.append({"variant_id": row.variant_id, "reason": f"embed_failed:{exc}"})
                continue
            for l in layers:
                vectors[l].append(delta_z(z_ref[l][0], z_alt[l][0]))
            rows.append(row)

        if not rows:
            print(f"  shard {shard}: no usable variants", flush=True)
            continue
        meta_template = pd.DataFrame({
            "variant_id": [r.variant_id for r in rows],
            "cell_type_if_relevant": pd.NA,
            "group_id": [r.locus_group for r in rows],
            "fold": [r.fold for r in rows],
            "ref": [r.ref for r in rows],
            "alt": [r.alt for r in rows],
            "experimental_effect": pd.NA,
            "qc_pass": True,
            "embedding_file": shard_paths(directories[layers[0]], shard)[0].name,
            "embedding_row": np.arange(len(rows)),
        })[SINGLE_COLUMNS]
        if skipped:
            skip_path = directories[layers[0]] / f"delta_z.shard-{shard:04d}.skipped.tsv"
            pd.DataFrame(skipped).to_csv(skip_path, sep="\t", index=False)
            print(f"  shard {shard}: skipped {len(skipped)} variant(s) -> {skip_path.name}",
                  flush=True)
        elapsed = time.time() - started
        for l in layers:
            array = np.vstack(vectors[l]).astype(np.float32)
            record = write_shard(directories[l], shard, array, meta_template.copy())
            print(f"  shard {shard} [{l}]: {record['rows']} rows, dim {record['dim']}, "
                  f"sha {record['sha256'][:12]}", flush=True)
        print(f"  shard {shard}: {len(rows)} variants x {len(layers)} layers in {elapsed:.1f}s "
              f"({elapsed / max(1, len(rows)):.2f}s/variant)", flush=True)


if __name__ == "__main__":
    main()
