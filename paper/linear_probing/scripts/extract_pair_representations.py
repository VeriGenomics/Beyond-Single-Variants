#!/usr/bin/env python3
"""Extract frozen four-haplotype representations for assayed variant pairs (Part 8 input).

For every pair (A, B) this writes the RAW pooled embedding of all four haplotypes --
    00 = REF/REF, 10 = ALT_A/REF_B, 01 = REF_A/ALT_B, 11 = ALT_A/ALT_B
-- not a delta. score_haplotypes() needs the raw vectors: the intercept and centring terms cancel in
the contrast f(z11) - f(z10) - f(z01) + f(z00) only when all four are transformed by the same fitted
scaler, which is exactly what the pair CLI does.

WINDOW CHOICE
    Every pair in both studies is within 200 bp: Siraj max 139 bp apart, Abell max 74 (checked over
    all 2,504 and 2,038 unique coordinate pairs). Both variants therefore fit inside one designed
    oligo, which is how they were assayed as diplotypes in a single MPRA construct.

    The context is centred on the pair MIDPOINT and pooled over the same [-99, +100] oligo window
    used for singles. Because the maximum half-separation is ~70 bp and the window reaches +/-99,
    BOTH variants always fall inside the pooled span. Critically, all four haplotypes of a pair share
    one window by construction -- the pilot showed that identical token spans across haplotypes is
    the property the interaction contrast depends on, and a per-haplotype window shift would silently
    mix unrelated positions.

ALL SIX CANDIDATE LAYERS are extracted, matching the singles strategy: Decision 1 is unresolved, and
the T1 sweep showed layer choice is not a minor detail (up to a 4.3x spread on Kircher).

Shard format, resumability and the sentinel contract are identical to extract_representations.py.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

from extract_representations import (  # noqa: E402
    ACGT, EVO2_CHECKPOINT, FASTA, HIST, NT_CHECKPOINT, layer_directory, shard_is_complete,
    shard_paths, write_shard,
)
from path_safety import PROJECT_ROOT  # noqa: E402
from representations import Evo2Backend, Item, NTBackend, oligo_base_window  # noqa: E402
from sequence_utils import fetch_single, substitute_snv  # noqa: E402

HAPLOTYPES = ("00", "10", "01", "11")
PAIR_COLUMNS = ["pair_id", "group_id", "fold", "haplotype", "embedding_file", "embedding_row"]

import site_config  # noqa: E402

# resolved per cluster; the tables themselves ship inside this package under source_tables/
PAIR_TABLES = {ds: site_config.pair_table(ds) for ds in ("siraj", "abell")}


def stable_pair_id(dataset: str, a: str, b: str) -> str:
    """Must match build_labels_and_splits.py exactly, or pairs cannot be joined to their groups."""
    canonical = "||".join(sorted((a, b)))
    return f"{dataset}_pair_{hashlib.sha256(canonical.encode()).hexdigest()[:20]}"


def variant_key(chrom, pos, ref, alt) -> str:
    return f"{chrom}:{int(pos)}:{ref}:{alt}"


def load_pairs(root: Path, dataset: str) -> pd.DataFrame:
    table = pd.read_csv(PAIR_TABLES[dataset], sep="\t", low_memory=False)
    cols = ["chrom1", "pos1", "ref1", "alt1", "chrom2", "pos2", "ref2", "alt2"]
    pairs = table[cols].drop_duplicates().reset_index(drop=True)

    pairs["variant_a"] = [variant_key(*r) for r in pairs[["chrom1", "pos1", "ref1", "alt1"]].itertuples(index=False)]
    pairs["variant_b"] = [variant_key(*r) for r in pairs[["chrom2", "pos2", "ref2", "alt2"]].itertuples(index=False)]
    pairs["pair_id"] = [stable_pair_id(dataset, a, b)
                        for a, b in zip(pairs.variant_a, pairs.variant_b)]

    # group/fold come from the FROZEN split manifest; both members share one group by construction
    # (verified 0 of 2504 Siraj and 0 of 2038 Abell pairs split across folds)
    splits = pd.read_csv(root / f"splits/{dataset}_probe_folds.tsv", sep="\t", low_memory=False)
    lookup = splits.set_index("variant_id")[["locus_group", "fold"]]
    pairs = pairs.join(lookup, on="variant_a")
    missing = pairs.locus_group.isna()
    if missing.any():
        raise SystemExit(f"{int(missing.sum())} pairs whose variant_a is absent from the frozen "
                         f"split manifest, e.g. {pairs.loc[missing,'variant_a'].head(3).tolist()}")
    b_groups = pairs.variant_b.map(splits.set_index("variant_id").locus_group)
    disagree = (b_groups != pairs.locus_group) & b_groups.notna()
    if disagree.any():
        raise SystemExit(f"{int(disagree.sum())} pairs whose two members are in DIFFERENT groups -- "
                         "locus-held-out scoring would be invalid")
    return pairs.sort_values("pair_id").reset_index(drop=True)


def build_haplotypes(fasta, row, context: int, phase: int | None):
    """Four sequences sharing one context centred on the pair midpoint."""
    centre_pos = (int(row.pos1) + int(row.pos2)) // 2
    # fetch against the midpoint, then locate each variant inside that window
    seq, centre_idx, start0 = fetch_single(fasta, row.chrom1, centre_pos,
                                           str(fasta[str(row.chrom1)][centre_pos - 1]).upper(),
                                           context, nt_phase=phase)
    i1 = int(row.pos1) - 1 - start0
    i2 = int(row.pos2) - 1 - start0
    lo, hi = oligo_base_window(centre_idx, context)
    if not (lo <= i1 <= hi and lo <= i2 <= hi):
        raise ValueError(f"variant outside pooled window: i1={i1} i2={i2} window=[{lo},{hi}]")
    # Check canonical-SNV FIRST so indels are labelled as indels. Previously the REF check ran
    # first and compared a single genome base against a multi-base REF like "TG", reporting an
    # indel as "reference mismatch" -- the right pairs were excluded, under a misleading reason.
    # (Verified: 322/322 Siraj and 245/245 skipped pairs are indels, 0 non-indels skipped.)
    for ref, alt, which in ((row.ref1, row.alt1, 1), (row.ref2, row.alt2, 2)):
        if not (len(str(ref)) == len(str(alt)) == 1
                and str(ref) in "ACGT" and str(alt) in "ACGT" and str(ref) != str(alt)):
            raise ValueError(f"noncanonical_snv:variant{which}:{ref}>{alt}")
    if seq[i1] != str(row.ref1).upper() or seq[i2] != str(row.ref2).upper():
        raise ValueError(f"reference mismatch at {row.chrom1}:{row.pos1}/{row.pos2}")
    if set(seq) - ACGT:
        raise ValueError("non_ACGT_in_context")

    h00 = seq
    h10 = substitute_snv(h00, i1, row.ref1, row.alt1)
    h01 = substitute_snv(h00, i2, row.ref2, row.alt2)
    h11 = substitute_snv(h10, i2, row.ref2, row.alt2)
    return {"00": h00, "10": h10, "01": h01, "11": h11}, centre_idx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["nt", "evo2"])
    ap.add_argument("--dataset", required=True, choices=["siraj", "abell"])
    ap.add_argument("--layers", required=True)
    ap.add_argument("--shard-size", type=int, default=128)
    ap.add_argument("--shard-select", default="")
    ap.add_argument("--shards", default="")
    ap.add_argument("--root", default=str(PROJECT_ROOT))
    args = ap.parse_args()

    root = Path(args.root).resolve()
    layers = [x for x in args.layers.split(",") if x]
    dirs = {l: layer_directory(root, args.model, args.dataset, l) / "pairs" for l in layers}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    pairs = load_pairs(root, args.dataset)
    n_shards = (len(pairs) + args.shard_size - 1) // args.shard_size
    if args.shards:
        wanted = [int(x) for x in args.shards.split(",") if x != ""]
    elif args.shard_select:
        i, n = (int(x) for x in args.shard_select.split("/"))
        wanted = list(range(i, n_shards, n))
    else:
        wanted = list(range(n_shards))

    print(f"{args.model}/{args.dataset} PAIRS: {len(pairs)} pairs, {n_shards} shards of "
          f"{args.shard_size}, {len(layers)} layers; this job handles {len(wanted)}", flush=True)
    todo = [i for i in wanted if not all(shard_is_complete(d, i) for d in dirs.values())]
    print(f"resume: {len(wanted) - len(todo)} complete, {len(todo)} to compute", flush=True)
    if not todo:
        return

    from pyfaidx import Fasta
    backend = (NTBackend(str(site_config.nt_checkpoint())) if args.model == "nt"
               else Evo2Backend("evo2_7b", local_path=str(site_config.evo2_checkpoint())))
    fasta = Fasta(str(site_config.reference_fasta()), as_raw=True, sequence_always_upper=True)
    context = backend.CONTEXT
    phase = NTBackend.PHASE if args.model == "nt" else None

    for shard in todo:
        chunk = pairs.iloc[shard * args.shard_size:(shard + 1) * args.shard_size]
        started = time.time()
        rows, vecs, skipped = [], {l: [] for l in layers}, []
        for row in chunk.itertuples(index=False):
            try:
                haps, centre = build_haplotypes(fasta, row, context, phase)
            except (ValueError, KeyError) as exc:
                skipped.append({"pair_id": row.pair_id, "reason": str(exc)})
                continue
            try:
                got = {h: backend.embed([Item(haps[h], centre)], layers) for h in HAPLOTYPES}
            except ValueError as exc:
                skipped.append({"pair_id": row.pair_id, "reason": f"embed_failed:{exc}"})
                continue
            for h in HAPLOTYPES:
                for l in layers:
                    vecs[l].append(got[h][l][0])
                rows.append({"pair_id": row.pair_id, "group_id": row.locus_group,
                             "fold": int(row.fold), "haplotype": h})

        if not rows:
            print(f"  shard {shard}: no usable pairs", flush=True)
            continue
        meta = pd.DataFrame(rows)
        meta["embedding_file"] = shard_paths(dirs[layers[0]], shard)[0].name
        meta["embedding_row"] = np.arange(len(rows))
        meta = meta[PAIR_COLUMNS]
        if skipped:
            pd.DataFrame(skipped).to_csv(
                dirs[layers[0]] / f"delta_z.shard-{shard:04d}.skipped.tsv", sep="\t", index=False)
        elapsed = time.time() - started
        for l in layers:
            rec = write_shard(dirs[l], shard, np.vstack(vecs[l]).astype(np.float32), meta.copy())
            print(f"  shard {shard} [{l}]: {rec['rows']} rows (={rec['rows']//4} pairs x 4 hap), "
                  f"dim {rec['dim']}, sha {rec['sha256'][:12]}", flush=True)
        print(f"  shard {shard}: {len(rows)//4} pairs x {len(layers)} layers in {elapsed:.1f}s, "
              f"{len(skipped)} skipped", flush=True)


if __name__ == "__main__":
    main()
