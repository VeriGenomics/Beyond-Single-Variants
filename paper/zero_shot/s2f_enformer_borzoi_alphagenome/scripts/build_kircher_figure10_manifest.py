#!/usr/bin/env python3
"""Build Borzoi Supplementary Fig. 10 inputs from Kircher MPRA TSVs."""

from __future__ import annotations

import os
import argparse
from pathlib import Path

import pandas as pd

from variant_prediction_common import canonicalize_cell_type


FIGURE10_ELEMENTS = [
    {
        "element": "F9",
        "file_stem": "F9",
        "element_type": "promoter",
        "target_gene": "F9",
        "assay_cell_line": "HepG2",
        "model_cell_type": "K562",
        "notes": "Borzoi Supplementary Fig. 10 notes F9 was switched to K562.",
    },
    {
        "element": "LDLR",
        "file_stem": "LDLR",
        "element_type": "promoter",
        "target_gene": "LDLR",
        "assay_cell_line": "HepG2",
        "model_cell_type": "HepG2",
        "notes": "",
    },
    {
        "element": "GP1BA",
        "file_stem": "GP1BA",
        "element_type": "promoter",
        "target_gene": "GP1BB",
        "assay_cell_line": "HEL 92.1.7",
        "model_cell_type": "K562",
        "notes": "Kircher portal labels the promoter GP1BB; OSF file/Figure 10 label use GP1BA.",
    },
    {
        "element": "HBB",
        "file_stem": "HBB",
        "element_type": "promoter",
        "target_gene": "HBB",
        "assay_cell_line": "HEL 92.1.7",
        "model_cell_type": "K562",
        "notes": "",
    },
    {
        "element": "HBG1",
        "file_stem": "HBG1",
        "element_type": "promoter",
        "target_gene": "HBG1",
        "assay_cell_line": "HEL 92.1.7",
        "model_cell_type": "K562",
        "notes": "",
    },
    {
        "element": "PKLR",
        "file_stem": "PKLR-48h",
        "element_type": "promoter",
        "target_gene": "PKLR",
        "assay_cell_line": "K562",
        "model_cell_type": "K562",
        "notes": "Kircher portal lists PKLR 48h as the main MPRA condition.",
    },
    {
        "element": "HNF4A",
        "file_stem": "HNF4A",
        "element_type": "promoter",
        "target_gene": "HNF4A",
        "assay_cell_line": "HEK293T",
        "model_cell_type": "HEK293T",
        "notes": "",
    },
    {
        "element": "MSMB",
        "file_stem": "MSMB",
        "element_type": "promoter",
        "target_gene": "MSMB",
        "assay_cell_line": "HEK293T",
        "model_cell_type": "HEK293T",
        "notes": "",
    },
    {
        "element": "TERT",
        "file_stem": "TERT-GBM",
        "element_type": "promoter",
        "target_gene": "TERT",
        "assay_cell_line": "SF7996/GBM",
        "model_cell_type": "glioblastoma",
        "notes": "TERT-GBM chosen for the Figure 10 TERT benchmark; other TERT files are retained in the download.",
    },
    {
        "element": "SORT1",
        "file_stem": "SORT1",
        "element_type": "enhancer",
        "target_gene": "SORT1",
        "assay_cell_line": "HepG2",
        "model_cell_type": "HepG2",
        "notes": "",
    },
    {
        "element": "MYCrs6983267",
        "file_stem": "MYCrs6983267",
        "element_type": "enhancer",
        "target_gene": "MYC",
        "assay_cell_line": "HEK293T",
        "model_cell_type": "HEK293T",
        "notes": "",
    },
    {
        "element": "ZFAND3",
        "file_stem": "ZFAND3",
        "element_type": "enhancer",
        "target_gene": "ZFAND3",
        "assay_cell_line": "MIN6",
        "model_cell_type": "pancreas",
        "notes": "",
    },
    {
        "element": "IRF6",
        "file_stem": "IRF6",
        "element_type": "enhancer",
        "target_gene": "IRF6",
        "assay_cell_line": "HaCaT",
        "model_cell_type": "keratinocyte",
        "notes": "",
    },
    {
        "element": "IRF4",
        "file_stem": "IRF4",
        "element_type": "enhancer",
        "target_gene": "IRF4",
        "assay_cell_line": "SK-MEL-28",
        "model_cell_type": "SK-MEL",
        "notes": "",
    },
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--kircher_dir",
        default=os.environ.get("PROJECT_ROOT", ".") + "/kircher_mpra_grch38",
    )
    ap.add_argument(
        "--outdir",
        default=os.environ.get("PROJECT_ROOT", ".") + "/kircher_figure10_inputs",
    )
    ap.add_argument("--snv_only", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--borzoi_shard_size", type=int, default=20)
    ap.add_argument("--enformer_shard_size", type=int, default=40)
    return ap.parse_args()


def read_element(kircher_dir: Path, meta: dict[str, str]) -> pd.DataFrame:
    path = kircher_dir / f"GRCh38_{meta['file_stem']}.tsv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, sep="\t")
    required = {"Chromosome", "Position", "Ref", "Alt", "Tags", "DNA", "RNA", "Value", "P-Value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")

    out = df.rename(
        columns={
            "Chromosome": "chrom",
            "Position": "pos",
            "Ref": "ref",
            "Alt": "alt",
            "Tags": "kircher_tags",
            "DNA": "kircher_dna",
            "RNA": "kircher_rna",
            "Value": "observed_log2_effect",
            "P-Value": "observed_p_value",
        }
    ).copy()
    out = out[pd.to_numeric(out["pos"], errors="coerce").notna()].copy()
    for key, value in meta.items():
        out[key] = value
    out["source_table"] = meta["element"]
    out["cell_type"] = out["model_cell_type"].map(canonicalize_cell_type)
    out["chrom"] = out["chrom"].map(normalize_chrom)
    out["pos"] = out["pos"].astype(int)
    out["ref"] = out["ref"].astype(str).str.upper()
    out["alt"] = out["alt"].astype(str).str.upper()
    out["is_snv"] = (out["ref"].str.len() == 1) & (out["alt"].str.len() == 1) & (out["alt"] != "-")
    out["variant_id"] = (
        out["element"]
        + "|"
        + out["chrom"]
        + ":"
        + out["pos"].astype(str)
        + ":"
        + out["ref"]
        + ">"
        + out["alt"]
    )
    return out


def normalize_chrom(value: object) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if text.startswith("chr"):
        return text
    return f"chr{text}"


def build_shards(manifest: pd.DataFrame, shard_size: int, model_name: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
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
    kircher_dir = Path(args.kircher_dir)
    outdir = Path(args.outdir)
    shard_dir = outdir / "shards"
    outdir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    element_map = pd.DataFrame(FIGURE10_ELEMENTS)
    element_map.to_csv(outdir / "figure10_element_map.tsv", sep="\t", index=False)

    observed = pd.concat([read_element(kircher_dir, meta) for meta in FIGURE10_ELEMENTS], ignore_index=True)
    observed = observed.sort_values(["element_type", "element", "chrom", "pos", "ref", "alt"]).reset_index(drop=True)
    observed.to_csv(outdir / "figure10_observed_all_variants.tsv", sep="\t", index=False)

    manifest = observed.copy()
    if args.snv_only:
        manifest = manifest[manifest["is_snv"]].copy()
    manifest = manifest.drop_duplicates(["source_table", "cell_type", "chrom", "pos", "ref", "alt"]).reset_index(drop=True)
    manifest["manifest_row"] = range(len(manifest))
    manifest.to_csv(outdir / "variant_manifest.tsv", sep="\t", index=False)

    summary = (
        observed.groupby(["element_type", "element", "file_stem", "cell_type", "target_gene"], dropna=False)
        .agg(
            n_total=("variant_id", "size"),
            n_snv=("is_snv", "sum"),
            median_tags=("kircher_tags", "median"),
        )
        .reset_index()
    )
    summary["n_indel_or_other"] = summary["n_total"] - summary["n_snv"]
    summary.to_csv(outdir / "figure10_observed_summary.tsv", sep="\t", index=False)

    build_shards(manifest, args.borzoi_shard_size, "borzoi").to_csv(
        shard_dir / "borzoi_shards.tsv", sep="\t", index=False
    )
    build_shards(manifest, args.enformer_shard_size, "enformer").to_csv(
        shard_dir / "enformer_shards.tsv", sep="\t", index=False
    )

    print(f"wrote={outdir / 'variant_manifest.tsv'}")
    print(f"n_observed_all={len(observed)}")
    print(f"n_manifest={len(manifest)} snv_only={args.snv_only}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
