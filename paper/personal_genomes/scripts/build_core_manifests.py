#!/usr/bin/env python3
"""Validate released Huang tables and create canonical benchmark manifests."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "source_repo"
PRED_DIR = REPO / "predictions"
GENES_CSV = REPO / "data/gene_list.csv"
SAMPLES_TXT = REPO / "consensus/samples.txt"


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    for directory in (
        "manifests",
        "stats",
        "metadata",
        "expression",
        "predictions_original",
    ):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)

    genes = pd.read_csv(
        GENES_CSV,
        header=None,
        names=["gene_id", "chromosome", "TSS", "gene_symbol", "strand"],
        dtype={"gene_id": str, "chromosome": str, "gene_symbol": str, "strand": str},
    )
    genes["chromosome"] = "chr" + genes["chromosome"].str.removeprefix("chr")
    genes["TSS"] = genes["TSS"].astype(int)
    if len(genes) != 3259 or genes["gene_id"].nunique() != 3259:
        raise RuntimeError(f"Unexpected gene list dimensions: {genes.shape}")
    genes.to_csv(ROOT / "manifests/genes.tsv", sep="\t", index=False)

    sample_list = [line.strip() for line in SAMPLES_TXT.read_text().splitlines() if line.strip()]
    if len(sample_list) != 421 or len(set(sample_list)) != 421:
        raise RuntimeError(f"Expected 421 unique samples, found {len(sample_list)}")

    pred_path = PRED_DIR / "enformer_sample_preds.csv"
    expr_path = PRED_DIR / "geuvadis_peer_normalized.csv"
    ref_path = PRED_DIR / "all_models_ref_preds.csv"
    pred = pd.read_csv(pred_path, index_col=0)
    expr = pd.read_csv(expr_path, index_col=0)
    ref = pd.read_csv(ref_path, index_col=0)
    expected_shape = (421, 3259)
    if pred.shape != expected_shape or expr.shape != expected_shape:
        raise RuntimeError(f"Unexpected released matrices: pred={pred.shape}, expression={expr.shape}")
    if ref.shape != (3259, 4):
        raise RuntimeError(f"Unexpected reference table dimensions: {ref.shape}")

    manifest = pd.DataFrame({"sample_id": sample_list})
    manifest["present_in_sample_list"] = True
    manifest["present_in_expression"] = manifest["sample_id"].isin(expr.index)
    manifest["present_in_original_prediction"] = manifest["sample_id"].isin(pred.index)
    manifest["present_in_genotype_vcf"] = pd.NA
    manifest.to_csv(ROOT / "manifests/individuals.tsv", sep="\t", index=False)
    if not manifest[["present_in_expression", "present_in_original_prediction"]].all().all():
        raise RuntimeError("The released sample list is not a 421-way expression/prediction intersection")

    # Materializing this compact two-column index is inexpensive (~1.37M rows).
    pairs_path = ROOT / "manifests/gene_individual_pairs.tsv.gz"
    with gzip.open(pairs_path, "wt", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["sample_id", "gene_id"])
        for sample in sample_list:
            writer.writerows((sample, gene_id) for gene_id in genes["gene_id"])

    common_samples = [sample for sample in sample_list if sample in pred.index and sample in expr.index]
    common_genes = [gene for gene in pred.columns if gene in expr.columns]
    pred_aligned = pred.loc[common_samples, common_genes]
    expr_aligned = expr.loc[common_samples, common_genes]
    per_gene = []
    for gene in common_genes:
        valid = pred_aligned[gene].notna() & expr_aligned[gene].notna()
        rho = spearmanr(pred_aligned.loc[valid, gene], expr_aligned.loc[valid, gene]).statistic
        per_gene.append((gene, int(valid.sum()), rho))
    corr = pd.DataFrame(per_gene, columns=["gene_symbol", "n_samples", "spearman"])
    corr.to_csv(ROOT / "stats/fig1c_cross_individual_per_gene.tsv.gz", sep="\t", index=False)

    summary = {
        "n_genes_gene_list": int(len(genes)),
        "n_individuals_sample_list": int(len(sample_list)),
        "n_person_gene_observations_expected": int(len(genes) * len(sample_list)),
        "n_raw_phased_haplotypes_expected": int(2 * len(genes) * len(sample_list)),
        "prediction_shape": list(pred.shape),
        "expression_shape": list(expr.shape),
        "reference_prediction_shape": list(ref.shape),
        "prediction_nonmissing": int(pred.notna().sum().sum()),
        "expression_nonmissing": int(expr.notna().sum().sum()),
        "common_samples": len(common_samples),
        "common_genes": len(common_genes),
        "per_gene_sample_count_min": int(corr["n_samples"].min()),
        "per_gene_sample_count_median": float(corr["n_samples"].median()),
        "per_gene_sample_count_max": int(corr["n_samples"].max()),
        "cross_individual_spearman_mean": float(corr["spearman"].mean()),
        "cross_individual_spearman_median": float(corr["spearman"].median()),
        "cross_individual_spearman_std": float(corr["spearman"].std()),
        "cross_individual_spearman_p10": float(corr["spearman"].quantile(0.10)),
        "cross_individual_spearman_p90": float(corr["spearman"].quantile(0.90)),
    }
    (ROOT / "stats/released_data_validation.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Small released files are linked, not copied, preserving originals and space.
    for source, destination in (
        (expr_path, ROOT / "expression/geuvadis_peer_normalized.csv"),
        (pred_path, ROOT / "predictions_original/enformer_sample_preds.csv"),
        (ref_path, ROOT / "predictions_original/all_models_ref_preds.csv"),
    ):
        if not destination.exists():
            destination.symlink_to(os.path.relpath(source, destination.parent))

    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    now = datetime.now(timezone.utc).isoformat()
    provenance_rows = []
    for path, source_url, role in (
        (GENES_CSV, "https://github.com/ni-lab/personalized-expression-benchmark", "gene list"),
        (SAMPLES_TXT, "https://github.com/ni-lab/personalized-expression-benchmark", "sample list"),
        (pred_path, "https://github.com/ni-lab/personalized-expression-benchmark", "released Enformer predictions"),
        (expr_path, "https://github.com/ni-lab/personalized-expression-benchmark", "released expression"),
        (ref_path, "https://github.com/ni-lab/personalized-expression-benchmark", "released reference predictions"),
    ):
        provenance_rows.append(
            {
                "source": source_url,
                "source_version": commit,
                "retrieved_utc": now,
                "download_command": f"git clone {source_url}",
                "checksum_type": "sha256",
                "checksum": sha256(path),
                "bytes": path.stat().st_size,
                "local_path": str(path.relative_to(ROOT)),
                "status": "verified",
                "notes": role,
            }
        )
    pd.DataFrame(provenance_rows).to_csv(ROOT / "metadata/DATA_PROVENANCE.tsv", sep="\t", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
