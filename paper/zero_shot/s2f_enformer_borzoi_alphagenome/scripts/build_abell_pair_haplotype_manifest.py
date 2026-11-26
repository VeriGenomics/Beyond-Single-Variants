#!/usr/bin/env python3
"""Build an Abell pair-haplotype manifest for four-haplotype model scoring."""

from __future__ import annotations

import os
import argparse
from pathlib import Path

import pandas as pd

from variant_prediction_common import canonicalize_cell_type


PROJECT_DIR = Path(os.environ.get("PROJECT_ROOT", "."))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair_table", default=str(PROJECT_DIR / "abell_pair_level_table.hg38.tsv"))
    ap.add_argument("--outdir", default=str(PROJECT_DIR / "abell_pair_haplotype_predictions/inputs"))
    ap.add_argument("--n_test_pairs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20260816)
    ap.add_argument("--require_snv", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--require_activity", action=argparse.BooleanOptionalAction, default=True)
    return ap.parse_args()


def as_numeric(df: pd.DataFrame, cols: list[str]) -> None:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")


def add_pair_fields(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["source_table"] = "abell"
    df["pair_row_index"] = df.index.astype(int)
    df["pair_id"] = df["pair_row_index"].map(lambda x: f"abell_pair_{x:05d}")
    df["cell_type_original"] = df["cell_type"].astype(str)
    df["cell_type"] = df["cell_type"].map(canonicalize_cell_type)
    df["distance"] = (df["pos2"].astype(int) - df["pos1"].astype(int)).abs()
    df["is_snv_pair"] = (
        df["ref1"].astype(str).str.len().eq(1)
        & df["alt1"].astype(str).str.len().eq(1)
        & df["ref2"].astype(str).str.len().eq(1)
        & df["alt2"].astype(str).str.len().eq(1)
    )
    df["same_chrom"] = df["chrom1"].astype(str).eq(df["chrom2"].astype(str))
    df["both_ref_match"] = df["hg38_ref_check1"].astype(str).str.lower().eq("match") & df[
        "hg38_ref_check2"
    ].astype(str).str.lower().eq("match")

    # Abell S7 reports fitted coefficients for var1, var2, and joint haplotype.
    # The paper-level interaction is joint - var1 - var2, so set ref/ref to 0
    # for compatibility with the generic four-haplotype epsilon formula.
    df["activity_refref"] = 0.0
    df["activity_altref"] = df["activity_var1"]
    df["activity_refalt"] = df["activity_var2"]
    df["activity_altalt"] = df["activity_joint"]
    df["observed_epsilon_from_activity"] = (
        df["activity_altalt"] - df["activity_altref"] - df["activity_refalt"] + df["activity_refref"]
    )
    df["pair_center_pos1"] = ((df["pos1"].astype(int) + df["pos2"].astype(int)) // 2).astype(int)
    df["gene1"] = df["gene_id"]
    df["gene2"] = df["gene_id"]
    return df


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.pair_table, sep="\t")
    numeric_cols = [
        "pos1",
        "pos2",
        "activity_expr",
        "activity_var1",
        "activity_var2",
        "activity_joint",
        "mpra_epsilon",
    ]
    as_numeric(df, numeric_cols)
    df = add_pair_fields(df)

    filtered = df[df["same_chrom"] & df["both_ref_match"]].copy()
    if args.require_snv:
        filtered = filtered[filtered["is_snv_pair"]].copy()
    if args.require_activity:
        filtered = filtered[
            filtered[["activity_refref", "activity_altref", "activity_refalt", "activity_altalt"]]
            .notna()
            .all(axis=1)
        ].copy()

    manifest_cols = [
        "source_table",
        "pair_id",
        "pair_row_index",
        "cell_type",
        "cell_type_original",
        "chrom1",
        "pos1",
        "ref1",
        "alt1",
        "chrom2",
        "pos2",
        "ref2",
        "alt2",
        "distance",
        "pair_center_pos1",
        "is_snv_pair",
        "activity_refref",
        "activity_altref",
        "activity_refalt",
        "activity_altalt",
        "observed_epsilon_from_activity",
        "mpra_epsilon",
        "abell_non_additive_flag",
        "abell_non_additive_padj",
        "abell_official_nonadditive_flag",
        "abell_interaction_padj",
        "abell_interaction_effect_official",
        "abell_any_haplotype_hit",
        "deprecated_joint_haplotype_flag",
        "deprecated_joint_haplotype_padj",
        "pool",
        "gene1",
        "gene2",
        "source_pair_id",
        "variant1",
        "variant2",
        "variant1_hg19",
        "variant2_hg19",
    ]
    full_manifest = filtered[manifest_cols].sort_values(["cell_type", "chrom1", "pos1", "pos2"]).reset_index(
        drop=True
    )
    test_manifest = full_manifest.sample(n=min(args.n_test_pairs, len(full_manifest)), random_state=args.seed).sort_index()

    full_manifest.to_csv(outdir / "abell_pair_haplotype_manifest.full.tsv", sep="\t", index=False)
    test_manifest.to_csv(outdir / "abell_pair_haplotype_manifest.test20.tsv", sep="\t", index=False)

    summary = (
        filtered.groupby("cell_type", dropna=False)
        .agg(n_pairs=("pair_id", "size"), n_nonnull_mpra_epsilon=("mpra_epsilon", lambda s: s.notna().sum()))
        .reset_index()
    )
    summary.to_csv(outdir / "abell_pair_haplotype_manifest.summary.tsv", sep="\t", index=False)

    max_eps_diff = (filtered["observed_epsilon_from_activity"] - filtered["mpra_epsilon"]).abs().max()
    print(f"wrote_full_manifest={outdir / 'abell_pair_haplotype_manifest.full.tsv'}")
    print(f"wrote_test_manifest={outdir / 'abell_pair_haplotype_manifest.test20.tsv'}")
    print(f"n_full={len(full_manifest)} n_test={len(test_manifest)} max_epsilon_abs_diff={max_eps_diff:.6g}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
