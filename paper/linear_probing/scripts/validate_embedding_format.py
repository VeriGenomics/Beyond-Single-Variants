#!/usr/bin/env python3
"""Validate an embeddings/<model>/<dataset>/ directory against the shared schema.

MODEL-AGNOSTIC BY DESIGN. This is the script the AlphaGenome/Enformer/Borzoi side runs against their
own outputs before handing anything over, so it must not assume NT or Evo2 anywhere: no model name
is special-cased, no dimension is hardcoded, and the expected variant population comes from the
frozen labels/splits rather than from any model's coverage.

It exists so a format mismatch is caught HERE, cheaply, rather than deep inside run_linear_probe.py
after a full extraction has been paid for.

Checked
    schema        exact column set and dtypes for single_variant_metadata.tsv.gz and (where the
                  dataset has pairs) pair_metadata.tsv.gz
    identity      variant_id / pair_id unique; no nulls in key columns
    coverage      every variant_id exists in the frozen split manifest, and group_id/fold agree
                  with it exactly -- the splits are authoritative, metadata may not contradict them
    arrays        every referenced embedding file exists, is float32, is finite, and every
                  embedding_row is in range
    dimension     one consistent width across every array in the directory
    addressing    no two rows point at the same (embedding_file, embedding_row)
    haplotypes    pair metadata uses exactly the 00/10/01/11 vocabulary, four rows per pair_id

Usage
    python3 scripts/validate_embedding_format.py --model nt --dataset siraj
    python3 scripts/validate_embedding_format.py --model borzoi --dataset abell --root /path/to/bench
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

from io_utils import atomic_json  # noqa: E402
from path_safety import PROJECT_ROOT  # noqa: E402

SINGLE_COLUMNS = [
    "variant_id", "cell_type_if_relevant", "group_id", "fold", "ref", "alt",
    "experimental_effect", "qc_pass", "embedding_file", "embedding_row",
]
PAIR_COLUMNS = ["pair_id", "group_id", "fold", "haplotype", "embedding_file", "embedding_row"]
HAPLOTYPES = {"00", "10", "01", "11"}
DATASETS_WITH_PAIRS = {"siraj", "abell"}   # Kircher has no diplotype data

RESULTS: list[dict] = []


def check(name: str, passed: bool, detail: str = "") -> None:
    RESULTS.append({"check": name, "passed": bool(passed), "detail": detail})
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""),
          flush=True)


def load_arrays(directory: Path, files: pd.Series) -> tuple[dict, list]:
    arrays, problems = {}, []
    for name in sorted(set(files.astype(str))):
        path = directory / name
        if not path.exists():
            problems.append(f"missing file: {name}")
            continue
        try:
            arrays[name] = np.load(path, mmap_mode="r")
        except Exception as exc:  # noqa: BLE001 - report, do not abort the whole validation
            problems.append(f"unreadable {name}: {type(exc).__name__}: {exc}")
    return arrays, problems


def validate_table(frame: pd.DataFrame, directory: Path, kind: str) -> int | None:
    """Shared array checks for either table. Returns the embedding dimension if determinable."""
    arrays, problems = load_arrays(directory, frame.embedding_file)
    check(f"{kind}: every referenced embedding file exists and loads", not problems,
          "; ".join(problems[:3]) if problems else f"{len(arrays)} array(s)")
    if not arrays:
        return None

    dtypes = {str(a.dtype) for a in arrays.values()}
    check(f"{kind}: arrays are float32", dtypes == {"float32"}, f"dtypes {sorted(dtypes)}")

    widths = {a.shape[1] for a in arrays.values() if a.ndim == 2}
    ndims = {a.ndim for a in arrays.values()}
    check(f"{kind}: arrays are 2-D (rows x dim)", ndims == {2}, f"ndims {sorted(ndims)}")
    check(f"{kind}: one consistent embedding dimension", len(widths) == 1,
          f"widths {sorted(widths)}")

    out_of_range = [
        f"{f}[{r}]" for f, r in zip(frame.embedding_file.astype(str), frame.embedding_row)
        if f in arrays and not (0 <= int(r) < arrays[f].shape[0])
    ]
    check(f"{kind}: every embedding_row is in range", not out_of_range,
          f"{len(out_of_range)} out of range, e.g. {out_of_range[:3]}" if out_of_range else "")

    # Address uniqueness is per (file, row, cell_type), NOT per (file, row). A frozen sequence
    # representation does not depend on cell type, so a multi-cell-type dataset legitimately points
    # several rows at ONE embedding row -- Siraj has five. Checking (file, row) alone would flag
    # that correct design as a writer bug. What must never happen is the SAME cell type twice at
    # one address, which is what this catches.
    subset = ["embedding_file", "embedding_row"]
    if "cell_type_if_relevant" in frame.columns:
        subset.append("cell_type_if_relevant")
    dup = frame.duplicated(subset=subset).sum()
    check(f"{kind}: no two rows share one (file, row, cell_type) address", dup == 0,
          f"{dup} collisions")

    # sample rather than read every vector: enough to catch a systematically broken writer
    rng = np.random.default_rng(0)
    idx = rng.choice(len(frame), size=min(512, len(frame)), replace=False)
    bad = 0
    for i in idx:
        f, r = str(frame.embedding_file.iloc[i]), int(frame.embedding_row.iloc[i])
        if f in arrays and 0 <= r < arrays[f].shape[0]:
            if not np.isfinite(np.asarray(arrays[f][r])).all():
                bad += 1
    check(f"{kind}: sampled vectors are finite (no NaN/Inf)", bad == 0,
          f"{bad} of {len(idx)} sampled vectors non-finite")

    return next(iter(widths)) if len(widths) == 1 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="any model name; nothing is special-cased")
    parser.add_argument("--dataset", required=True, choices=["siraj", "abell", "kircher"])
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--embedding-dir", default="",
                        help="validate this directory instead of embeddings/<model>/<dataset>/. "
                             "Used for per-layer sweep directories; the default path is the "
                             "standard embeddings layout and is unchanged.")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    directory = (Path(args.embedding_dir).resolve() if args.embedding_dir
                 else root / f"embeddings/{args.model}/{args.dataset}")
    print(f"=== validating {directory} ===", flush=True)

    single_path = directory / "single_variant_metadata.tsv.gz"
    if not single_path.exists():
        check("single_variant_metadata.tsv.gz exists", False, str(single_path))
        finish(root, args, None)
        return
    check("single_variant_metadata.tsv.gz exists", True)

    single = pd.read_csv(single_path, sep="\t", low_memory=False)
    check("single: exact column set", list(single.columns) == SINGLE_COLUMNS,
          f"got {list(single.columns)}")
    if list(single.columns) != SINGLE_COLUMNS:
        finish(root, args, None)
        return

    check("single: variant_id is unique", not single.variant_id.duplicated().any()
          if "cell_type_if_relevant" not in single or single.cell_type_if_relevant.isna().all()
          else not single.duplicated(["variant_id", "cell_type_if_relevant"]).any(),
          "uniqueness is per (variant_id, cell_type_if_relevant) where cell types are present")

    key_nulls = {c: int(single[c].isna().sum())
                 for c in ("variant_id", "group_id", "fold", "embedding_file", "embedding_row")
                 if single[c].isna().any()}
    check("single: no nulls in key columns", not key_nulls, str(key_nulls))

    # the frozen split manifest is authoritative; metadata must agree, never contradict
    splits_path = root / f"splits/{args.dataset}_probe_folds.tsv"
    if splits_path.exists():
        splits = pd.read_csv(splits_path, sep="\t", low_memory=False)
        known = set(splits.variant_id)
        unknown = sorted(set(single.variant_id) - known)
        check("single: every variant_id exists in the frozen split manifest", not unknown,
              f"{len(unknown)} unknown, e.g. {unknown[:3]}" if unknown else f"{len(known)} known")

        merged = single.merge(splits[["variant_id", "locus_group", "fold"]],
                              on="variant_id", how="inner", suffixes=("", "_frozen"))
        bad_group = int((merged.group_id != merged.locus_group).sum())
        bad_fold = int((merged.fold != merged.fold_frozen).sum())
        check("single: group_id matches the frozen locus_group", bad_group == 0,
              f"{bad_group} mismatches")
        check("single: fold matches the frozen fold", bad_fold == 0, f"{bad_fold} mismatches")

        # coverage is reported, not enforced: a pilot subset is legitimately incomplete
        labels_path = root / f"labels/{args.dataset}_single_labels.tsv.gz"
        if labels_path.exists():
            lab = pd.read_csv(labels_path, sep="\t", usecols=["variant_id", "qc_pass"],
                              low_memory=False)
            expected = set(lab.loc[lab.qc_pass].variant_id)
            covered = len(expected & set(single.variant_id))
            print(f"  [info] covers {covered}/{len(expected)} QC-passing variants "
                  f"({covered / max(1, len(expected)):.1%}) -- partial coverage is expected for a "
                  f"pilot, and is reported rather than failed", flush=True)
    else:
        check("frozen split manifest present", False, str(splits_path))

    dim = validate_table(single, directory, "single")

    # ---- pairs -------------------------------------------------------------------------
    pair_path = directory / "pair_metadata.tsv.gz"
    if args.dataset in DATASETS_WITH_PAIRS and pair_path.exists():
        pair = pd.read_csv(pair_path, sep="\t", low_memory=False)
        check("pair: exact column set", list(pair.columns) == PAIR_COLUMNS,
              f"got {list(pair.columns)}")
        if list(pair.columns) == PAIR_COLUMNS:
            vocab = set(pair.haplotype.astype(str))
            check("pair: haplotype vocabulary is exactly {00,10,01,11}", vocab == HAPLOTYPES,
                  f"got {sorted(vocab)}")
            counts = pair.groupby("pair_id").haplotype.nunique()
            check("pair: exactly four distinct haplotypes per pair_id",
                  bool((counts == 4).all()), f"{int((counts != 4).sum())} pairs not equal to 4")
            check("pair: no duplicated (pair_id, haplotype)",
                  not pair.duplicated(["pair_id", "haplotype"]).any())
            pair_dim = validate_table(pair, directory, "pair")
            if dim is not None and pair_dim is not None:
                check("pair and single embeddings share one dimension", dim == pair_dim,
                      f"single {dim}, pair {pair_dim}")
    elif args.dataset in DATASETS_WITH_PAIRS:
        print(f"  [info] no pair_metadata.tsv.gz yet (expected for {args.dataset}; "
              f"required before pair transfer)", flush=True)
    else:
        print(f"  [info] {args.dataset} has no diplotype data, so no pair metadata is expected",
              flush=True)

    finish(root, args, dim)


def finish(root: Path, args, dim) -> None:
    failed = [r["check"] for r in RESULTS if not r["passed"]]
    status = "PASS" if not failed else "FAIL"
    tag = f"{args.model}_{args.dataset}"
    if args.embedding_dir:
        tag += "_" + Path(args.embedding_dir).name
    atomic_json({"model": args.model, "dataset": args.dataset, "status": status,
                 "embedding_dir": str(args.embedding_dir or ""),
                 "embedding_dim": dim, "checks": RESULTS},
                root / f"qc/format_validation_{tag}.json")
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed -- {status}", flush=True)
    if failed:
        for f in failed:
            print("  FAILED:", f)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
