#!/usr/bin/env python3
"""Merge and validate all 5 models' 500-gene results into unified tables for
figure generation. Read-only with respect to every upstream shard output --
writes only new files under pilot_results/final/. No model inference here.

Requires all of: pilot_results/raw/ + raw_confirmatory/ (enformer, borzoi,
alphagenome; 100+400 genes each) and raw_nt/, raw_evo2/ (500 genes each,
already combined -- these two were run directly against
manifests/combined_500_genes.tsv, not split by pilot/confirmatory).
"""

from __future__ import annotations

# scipy before pandas in this env (see statistical_analysis.py)
from scipy import stats  # noqa: E402,F401
from scipy.stats import spearmanr  # noqa: E402

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_common import load_gene_expression_key  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FINAL_DIR = ROOT / "pilot_results/final"
N_INDIVIDUALS = 421
# NT excludes HLA-C (ENSG00000204525): 595 unique SNVs / 709 unique haplotypes
# (84% of the theoretical max), which made full-haplotype masked scoring
# impractically slow (>3.5h with no completion).
# Documented exception, not a silent drop -- every other model keeps all 500.
EXPECTED_N_GENES = {"nt": 499, "evo2": 500, "alphagenome": 500, "enformer": 500, "borzoi": 500}
EXCLUDED_GENES = {"nt": {"ENSG00000204525": "HLA-C, excluded for compute reasons (extreme MHC polymorphism)"}}

MODEL_ORDER = ["nt", "evo2", "alphagenome", "enformer", "borzoi"]  # canonical order for all figures
MODEL_LABELS = {"nt": "NT", "evo2": "Evo2", "alphagenome": "AlphaGenome", "enformer": "Enformer", "borzoi": "Borzoi"}
MODEL_RAW_DIRS = {
    "enformer": [ROOT / "pilot_results/raw", ROOT / "pilot_results/raw_confirmatory"],
    "borzoi": [ROOT / "pilot_results/raw", ROOT / "pilot_results/raw_confirmatory"],
    "alphagenome": [ROOT / "pilot_results/raw", ROOT / "pilot_results/raw_confirmatory"],
    "nt": [ROOT / "pilot_results/raw_nt"],
    "evo2": [ROOT / "pilot_results/raw_evo2"],
}


def merge_model(model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    parts_ind, parts_gene = [], []
    for raw_dir in MODEL_RAW_DIRS[model]:
        per_ind_files = sorted(raw_dir.glob(f"{model}_shard*.per_individual.tsv.gz"))
        per_gene_files = sorted(raw_dir.glob(f"{model}_shard*.per_gene.tsv"))
        if not per_ind_files or not per_gene_files:
            raise RuntimeError(f"{model}: no shard files found in {raw_dir}")
        parts_ind.extend(pd.read_csv(f, sep="\t") for f in per_ind_files)
        parts_gene.extend(pd.read_csv(f, sep="\t") for f in per_gene_files)
    return pd.concat(parts_ind, ignore_index=True), pd.concat(parts_gene, ignore_index=True)


def validate_model(model: str, per_ind: pd.DataFrame, per_gene: pd.DataFrame) -> list[str]:
    errors = []
    n_genes = per_gene["gene_id"].nunique()
    expected = EXPECTED_N_GENES[model]
    if n_genes != expected:
        errors.append(f"{model}: expected {expected} genes, found {n_genes}")
    excluded = EXCLUDED_GENES.get(model, {})
    unexpectedly_present = set(excluded) & set(per_gene["gene_id"])
    if unexpectedly_present:
        errors.append(f"{model}: gene(s) expected to be excluded are present: {unexpectedly_present}")
    if per_gene["gene_id"].duplicated().any():
        dupes = per_gene.loc[per_gene["gene_id"].duplicated(keep=False), "gene_id"].unique().tolist()
        errors.append(f"{model}: duplicate gene_id in per_gene: {dupes}")
    dup_pairs = per_ind.duplicated(subset=["gene_id", "sample_id"], keep=False)
    if dup_pairs.any():
        errors.append(f"{model}: {dup_pairs.sum()} duplicate (gene_id, sample_id) rows")
    counts = per_ind.groupby("gene_id")["sample_id"].nunique()
    bad = counts[counts != N_INDIVIDUALS]
    if len(bad):
        errors.append(f"{model}: {len(bad)} gene(s) without {N_INDIVIDUALS} individuals: {bad.to_dict()}")
    for col in ["P_ref", "P_full", "P_add", "R"]:
        n_bad = (~np.isfinite(per_ind[col])).sum()
        if n_bad:
            errors.append(f"{model}: {n_bad} non-finite values in {col}")
    if set(per_gene["gene_id"]) != set(per_ind["gene_id"]):
        errors.append(f"{model}: gene_id mismatch between per_gene and per_individual")
    return errors


def compute_gene_stats(model: str, per_ind: pd.DataFrame, per_gene: pd.DataFrame, expr: pd.DataFrame, key: pd.DataFrame, gene_set: dict) -> pd.DataFrame:
    rows = []
    per_gene_indexed = per_gene.set_index("gene_id")
    key_indexed = key.set_index("gene_id")
    for gene_id, g in per_ind.groupby("gene_id"):
        g = g.set_index("sample_id")
        symbol = key_indexed.loc[gene_id, "gene_symbol"] if gene_id in key_indexed.index else np.nan
        expr_key = key_indexed.loc[gene_id, "expr_key"] if gene_id in key_indexed.index else np.nan
        rho_full = rho_add = delta_rho = np.nan
        n_expr_matched = 0
        if pd.notna(expr_key) and expr_key in expr.columns:
            common = g.index.intersection(expr.index)
            n_expr_matched = len(common)
            if n_expr_matched >= 10:
                observed = expr.loc[common, expr_key].to_numpy()
                rho_full, _ = spearmanr(g.loc[common, "P_full"], observed)
                rho_add, _ = spearmanr(g.loc[common, "P_add"], observed)
                delta_rho = rho_full - rho_add
        corr_full_add, _ = spearmanr(g["P_full"], g["P_add"])
        gene_meta = per_gene_indexed.loc[gene_id]
        rows.append({
            "model": model, "gene_id": gene_id, "gene_symbol": symbol,
            "set": gene_set.get(gene_id, "unknown"),
            "n_individuals": len(g), "n_expression_matched": n_expr_matched,
            "rho_full": rho_full, "rho_add": rho_add, "delta_rho": delta_rho,
            "corr_full_add": corr_full_add,
            "var_R": float(g["R"].var(ddof=1)), "mean_abs_R": float(g["R"].abs().mean()),
            "n_variants": int(gene_meta["n_unique_gene_variant_pairs"]),
            "n_unique_haplotypes": int(gene_meta["n_unique_full_haplotypes"]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    pilot_ids = set(pd.read_csv(ROOT / "manifests/pilot_100_genes.tsv", sep="\t")["gene_id"])
    confirmatory_ids = set(pd.read_csv(ROOT / "manifests/confirmatory_400_genes.tsv", sep="\t")["gene_id"])
    gene_set = {g: "pilot_100" for g in pilot_ids}
    gene_set.update({g: "confirmatory_400" for g in confirmatory_ids})

    key = load_gene_expression_key()
    expr = pd.read_csv(ROOT / "expression/geuvadis_peer_normalized.csv", index_col=0)

    all_errors = []
    per_ind_all, gene_stats_all = [], []
    for model in MODEL_ORDER:
        print(f"merging {model}...", flush=True)
        per_ind, per_gene = merge_model(model)
        errors = validate_model(model, per_ind, per_gene)
        all_errors.extend(errors)
        per_ind.insert(0, "model", model)
        per_ind_all.append(per_ind)
        gene_stats_all.append(compute_gene_stats(model, per_ind, per_gene, expr, key, gene_set))

    if all_errors:
        print("VALIDATION FAILED:", file=sys.stderr)
        for e in all_errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Validation passed for all 5 models (per-model gene counts: {EXPECTED_N_GENES}), "
          f"{N_INDIVIDUALS} individuals/gene, no dupes, no non-finite values.")
    for model, excluded in EXCLUDED_GENES.items():
        for gid, reason in excluded.items():
            print(f"  documented exclusion: {model} excludes {gid} ({reason})")

    merged_per_ind = pd.concat(per_ind_all, ignore_index=True)
    gene_stats = pd.concat(gene_stats_all, ignore_index=True)
    gene_stats["model"] = pd.Categorical(gene_stats["model"], categories=MODEL_ORDER, ordered=True)
    gene_stats = gene_stats.sort_values(["model", "gene_id"]).reset_index(drop=True)

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    merged_per_ind.to_csv(FINAL_DIR / "all5_per_individual.tsv.gz", sep="\t", index=False, compression="gzip")
    gene_stats.to_csv(FINAL_DIR / "all5_gene_summary.tsv", sep="\t", index=False)
    print(f"wrote {FINAL_DIR / 'all5_gene_summary.tsv'} ({len(gene_stats)} rows across 5 models, "
          f"sum(per-model gene counts)={sum(EXPECTED_N_GENES.values())})")
    print(f"wrote {FINAL_DIR / 'all5_per_individual.tsv.gz'}")

    print("\nper-model set counts:")
    print(gene_stats.groupby(["model", "set"]).size().unstack(fill_value=0))
    print("\nn_expression_matched (>=10) per model:")
    print(gene_stats.groupby("model")["n_expression_matched"].apply(lambda s: (s >= 10).sum()))


if __name__ == "__main__":
    main()
