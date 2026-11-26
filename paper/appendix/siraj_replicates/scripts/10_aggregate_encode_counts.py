#!/usr/bin/env python3
"""Stream one ENCODE MPRAcount barcode-level count matrix and aggregate to oligo level.

Input (stdin): tab-separated MPRAcount output with header
    Barcode  Oligo  plasmid_r1 .. plasmid_rK  <cell>_r1 .. <cell>_rM
Output: gzip TSV, one row per Oligo string (kept verbatim, including collapsed
"(a;b)" identical-sequence names), counts summed over barcodes per replicate
column, plus n_barcodes (barcodes with >0 plasmid counts in any replicate).

This mirrors MPRAsuite's own oligo aggregation ("oligonucleotide counts were
aggregated by addition across all barcodes", Siraj et al. Methods). No filtering
is done here; all filters are applied downstream.
"""
import argparse
import sys

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunksize", type=int, default=2_000_000)
    args = ap.parse_args()

    acc = None
    n_rows = 0
    reader = pd.read_csv(sys.stdin, sep="\t", chunksize=args.chunksize, dtype={"Barcode": str, "Oligo": str})
    for chunk in reader:
        n_rows += len(chunk)
        cols = [c for c in chunk.columns if c not in ("Barcode", "Oligo")]
        chunk[cols] = chunk[cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(np.int64)
        pcols = [c for c in cols if c.lower().startswith("plasmid")]
        chunk["n_barcodes"] = (chunk[pcols].sum(axis=1) > 0).astype(np.int64)
        g = chunk.groupby("Oligo", sort=False)[cols + ["n_barcodes"]].sum()
        acc = g if acc is None else acc.add(g, fill_value=0)
        print(f"rows={n_rows:,} oligos={len(acc):,}", file=sys.stderr, flush=True)
    acc = acc.astype(np.int64).reset_index()
    acc.to_csv(args.out, sep="\t", index=False, compression="gzip")
    print(f"DONE barcodes={n_rows:,} oligos={len(acc):,} columns={list(acc.columns)}", file=sys.stderr)


if __name__ == "__main__":
    main()
