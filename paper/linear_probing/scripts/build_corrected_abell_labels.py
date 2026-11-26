#!/usr/bin/env python3
"""Apply the Abell duplicate-(variant_id, cell_type) correction -> labels v1.0.2.

WHAT IS WRONG
    27,704 qc_pass rows in labels/abell_single_labels.tsv.gz cover only 26,912 distinct
    (variant_id, cell_type) keys. 792 keys carry exactly two qc_pass rows each (1,584 rows). The
    probe joins embeddings to labels on variant_id, so a duplicated key means one delta_z vector is
    paired with two different targets -- the same feature row appears twice with conflicting labels.
    In 400 of the 792 the two targets have OPPOSITE SIGN, so the pair is not even a noisy repeat.

WHY DROP RATHER THAN RECONCILE
    Averaging the two rows assumes they measure the same quantity; picking one assumes a principled
    reason to prefer it. Neither holds (see the cause breakdown below), so both would be inventing
    information. Dropping is the only choice that adds nothing.

    Rows are NOT deleted: qc_pass is flipped True -> False, matching the protocol's own rule that
    qc_pass is "a column, never a pre-applied filter, so the full population stays visible". Row
    count, column schema, group_id and fold are all unchanged, so splits/abell_probe_folds.tsv stays
    valid and no re-extraction is needed -- only a re-probe.

CAUSE (measured here; differs from the earlier attribution)
    An earlier description attributed all 792 to variants assayed in more than one `pool`. That is true of
    20 of them (2.5%). The actual breakdown, from this file:

      562 groups  both rows in pool 1KGTest, differing in geneID (two Ensembl gene IDs)
                  -- one variant scored against two different target genes
      210 groups  both rows in pool Sabeti, differing in geneID '+' vs '-'
                  -- geneID carries strand/orientation in the Sabeti pool, not a gene id; these are
                     the same variant in forward and reverse reporter orientation
       20 groups  genuinely spanning two pools (the stated cause)
      ---
      792 total

    The remedy is unchanged -- all three causes are "two non-exchangeable measurements under one
    key" and all three are dropped -- but the cause matters for anyone deciding later whether a
    reconciliation rule could recover these rows. A strand pair and a two-gene pair would need
    different rules, and neither is available from these columns.

    This also closes the separate "400 sign-disagreeing Abell duplicate labels" open item: those 400
    are a strict subset of these 792 groups, so they are excluded by this same flip.

REPRODUCIBILITY
    gzip is written with mtime=0 and no embedded filename, so two runs produce byte-identical
    output. Verify with: python3 scripts/build_corrected_abell_labels.py --check
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "labels/abell_single_labels.tsv.gz"
TARGET = ROOT / "labels/abell_single_labels.v1.0.2.tsv.gz"
MANIFEST = ROOT / "qc/abell_v1.0.2_excluded_rows.tsv"
KEY = ["variant_id", "cell_type"]

# the frozen v1.0.0 input this correction is defined against; refuse to run on anything else
SOURCE_SHA = "eb5d0cf82374e628eed09a5848f192597f088c09fff8424d452c2f062f25754b"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_reproducible_tsv_gz(df: pd.DataFrame, path: Path) -> None:
    """mtime=0 and filename="" -- otherwise gzip stamps both and the checksum drifts per run."""
    buf = io.StringIO()
    df.to_csv(buf, sep="\t", index=False)
    payload = buf.getvalue().encode()
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as gz:
            gz.write(payload)
    tmp.rename(path)


def classify(group: pd.DataFrame) -> str:
    if group["pool"].nunique(dropna=False) > 1:
        return "multi_pool"
    pool = str(group["pool"].iloc[0])
    genes = set(group["geneID"].astype(str))
    if genes <= {"+", "-"}:
        return f"same_pool_{pool}_opposite_strand"
    return f"same_pool_{pool}_multi_gene"


def build() -> pd.DataFrame:
    got = sha256(SOURCE)
    if got != SOURCE_SHA:
        raise SystemExit(
            f"{SOURCE} is not the frozen v1.0.0 file this correction is defined against.\n"
            f"  expected {SOURCE_SHA}\n  found    {got}\n"
            "  Refusing to run: the 792-group result below was measured on the frozen file and "
            "would be unverifiable against a different one.")

    df = pd.read_csv(SOURCE, sep="\t", low_memory=False)
    before = int(df.qc_pass.sum())

    passing = df[df.qc_pass]
    sizes = passing.groupby(KEY).size()
    dup_keys = sizes[sizes > 1].index
    if len(dup_keys) == 0:
        raise SystemExit("no duplicated qc_pass keys found -- correction already applied?")

    flip = df.qc_pass & pd.MultiIndex.from_frame(df[KEY]).isin(dup_keys)
    affected = df[flip].copy()
    affected["exclusion_reason"] = (
        affected.groupby(KEY, group_keys=False).apply(lambda g: pd.Series(classify(g), index=g.index)))

    out = df.copy()
    out.loc[flip, "qc_pass"] = False
    after = int(out.qc_pass.sum())

    print(f"source                     {SOURCE.name}  sha {got[:12]}")
    print(f"total rows (unchanged)     {len(df)}")
    print(f"qc_pass rows, before       {before}")
    print(f"duplicated qc_pass keys    {len(dup_keys)}  (all size 2)")
    print(f"rows flipped True->False   {int(flip.sum())}")
    print(f"qc_pass rows, after        {after}")
    print("cause breakdown:")
    for reason, n in affected.exclusion_reason.value_counts().items():
        print(f"    {n // 2:4d} groups  {reason}")

    # post-conditions: these are the claims this script makes, checked rather than asserted in prose
    still = out[out.qc_pass].groupby(KEY).size()
    assert (still <= 1).all(), f"{int((still > 1).sum())} duplicated keys remain"
    assert len(out) == len(df), "row count changed"
    assert list(out.columns) == list(df.columns), "column schema changed"
    for col in ("group_id", "fold"):
        assert out[col].equals(df[col]), f"{col} changed -- splits would be invalidated"
    assert not (df.qc_pass.astype(bool) < out.qc_pass.astype(bool)).any(), \
        "a row was turned ON; this correction may only turn rows off"
    print("post-conditions: 0 duplicate keys remain; rows/schema/group_id/fold unchanged; "
          "no row turned on")

    affected[KEY + ["pool", "geneID", "varID", "experimental_effect", "group_id", "fold",
                    "exclusion_reason"]].to_csv(MANIFEST, sep="\t", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="rebuild into a temp path and confirm it is byte-identical to the "
                         "existing output, instead of writing")
    args = ap.parse_args()

    out = build()
    if args.check:
        if not TARGET.exists():
            raise SystemExit(f"{TARGET} does not exist yet; run without --check first")
        probe = TARGET.with_suffix(".verify.tsv.gz")
        write_reproducible_tsv_gz(out, probe)
        a, b = sha256(TARGET), sha256(probe)
        probe.unlink()
        print(f"\nexisting {a}\nrebuilt  {b}")
        if a != b:
            raise SystemExit("NOT byte-reproducible")
        print("byte-reproducible: OK")
        return

    write_reproducible_tsv_gz(out, TARGET)
    print(f"\nwrote {TARGET.relative_to(ROOT)}  sha {sha256(TARGET)}")
    print(f"wrote {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
