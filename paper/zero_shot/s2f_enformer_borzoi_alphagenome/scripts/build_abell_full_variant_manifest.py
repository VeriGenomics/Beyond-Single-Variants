#!/usr/bin/env python3
"""Build a prediction manifest for Abell full single-variant S4 hg38 variants."""

from __future__ import annotations

import os
import argparse
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(os.environ.get("PROJECT_ROOT", "."))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--liftover_map",
        default=str(
            PROJECT_DIR
            / "share/abell_mpra_hg38_full/abell_supp_table_s4_hg19_to_hg38_liftover_map.tsv.gz"
        ),
    )
    ap.add_argument("--outdir", default=str(PROJECT_DIR / "prediction_inputs_abell_full"))
    ap.add_argument("--require_ref_match", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--enformer_shard_size", type=int, default=200)
    ap.add_argument("--borzoi_shard_size", type=int, default=100)
    ap.add_argument("--alphagenome_pt_shard_size", type=int, default=100)
    return ap.parse_args()


def build_shards(manifest: pd.DataFrame, shard_size: int, model_name: str) -> pd.DataFrame:
    rows = []
    shard_counter = 0
    grouped = manifest.sort_values(["source_table", "cell_type", "chrom", "pos", "ref", "alt"]).groupby(
        ["source_table", "cell_type"],
        dropna=False,
    )
    for (source_table, cell_type), sub in grouped:
        num_rows = len(sub)
        num_shards = (num_rows + shard_size - 1) // shard_size
        for shard_index in range(num_shards):
            start_idx = shard_index * shard_size
            end_idx = min(num_rows, (shard_index + 1) * shard_size)
            shard_counter += 1
            rows.append(
                {
                    "global_shard_id": f"shard_{shard_counter:05d}",
                    "model_name": model_name,
                    "source_table": source_table,
                    "cell_type": cell_type,
                    "shard_index": shard_index,
                    "num_shards": num_shards,
                    "start_row": start_idx,
                    "end_row_exclusive": end_idx,
                    "n_variants": end_idx - start_idx,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    shard_dir = outdir / "shards"
    outdir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    cols = [
        "variant_hg38",
        "hg38_chrom",
        "hg38_pos",
        "hg38_ref",
        "hg38_alt",
        "hg38_ref_check",
    ]
    df = pd.read_csv(args.liftover_map, sep="\t", usecols=cols, dtype=str)
    if args.require_ref_match:
        df = df[df["hg38_ref_check"].str.lower().eq("match")].copy()
    df = df.drop_duplicates("variant_hg38").copy()
    df["source_table"] = "abell"
    df["cell_type"] = "GM12878"
    df["chrom"] = df["hg38_chrom"]
    df["pos"] = pd.to_numeric(df["hg38_pos"], errors="raise").astype(int)
    df["ref"] = df["hg38_ref"].str.upper()
    df["alt"] = df["hg38_alt"].str.upper()
    df["variant_id"] = (
        df["source_table"]
        + "|"
        + df["cell_type"]
        + "|"
        + df["chrom"]
        + ":"
        + df["pos"].astype(str)
        + ":"
        + df["ref"]
        + ">"
        + df["alt"]
    )
    df["is_snv"] = df["ref"].str.len().eq(1) & df["alt"].str.len().eq(1)
    manifest = (
        df[
            [
                "source_table",
                "cell_type",
                "variant_id",
                "chrom",
                "pos",
                "ref",
                "alt",
                "is_snv",
                "variant_hg38",
                "hg38_ref_check",
            ]
        ]
        .sort_values(["source_table", "cell_type", "chrom", "pos", "ref", "alt"])
        .reset_index(drop=True)
    )
    manifest["manifest_row"] = range(len(manifest))
    manifest.to_csv(outdir / "variant_manifest.tsv", sep="\t", index=False)

    summary = (
        manifest.groupby(["source_table", "cell_type"], dropna=False)
        .agg(n_variants=("variant_id", "size"), n_snv=("is_snv", "sum"))
        .reset_index()
    )
    summary["n_indel"] = summary["n_variants"] - summary["n_snv"]
    summary.to_csv(outdir / "variant_manifest_summary.tsv", sep="\t", index=False)

    build_shards(manifest, args.enformer_shard_size, "enformer").to_csv(
        shard_dir / "enformer_shards.tsv", sep="\t", index=False
    )
    build_shards(manifest, args.borzoi_shard_size, "borzoi").to_csv(
        shard_dir / "borzoi_shards.tsv", sep="\t", index=False
    )
    build_shards(manifest, args.alphagenome_pt_shard_size, "alphagenome_pt").to_csv(
        shard_dir / "alphagenome_pt_shards.tsv", sep="\t", index=False
    )

    print(f"wrote_manifest={outdir / 'variant_manifest.tsv'}")
    print(f"n_manifest={len(manifest)}")
    print(summary.to_string(index=False))
    for name in ["enformer", "borzoi", "alphagenome_pt"]:
        path = shard_dir / f"{name}_shards.tsv"
        n_tasks = sum(1 for _ in path.open()) - 1
        print(f"{name}_array=0-{n_tasks - 1} n_tasks={n_tasks}")


if __name__ == "__main__":
    main()
