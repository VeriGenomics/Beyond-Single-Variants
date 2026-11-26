#!/usr/bin/env python3
"""Pass-count-balanced shard plan for the 400-gene confirmatory set, using
the exact per-gene forward-pass counts already computed by the completed
whole-genome feasibility job -- same method as
scripts/pilot/build_full_shard_manifest.py (the 100-gene pilot), just with
shard counts scaled to keep per-shard runtime comparable given 4x the genes.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

MEASURED_RATE_S = {"enformer": 0.507, "borzoi": 0.276, "alphagenome": 0.190}
TARGET_HOURS_PER_SHARD = 4.5


def lpt_bins(items: list[tuple[str, int]], n_bins: int) -> list[list[str]]:
    bins: list[list[str]] = [[] for _ in range(n_bins)]
    loads = [0] * n_bins
    for gene_id, cost in sorted(items, key=lambda x: -x[1]):
        i = min(range(n_bins), key=lambda k: loads[k])
        bins[i].append(gene_id)
        loads[i] += cost
    return bins


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes-tsv", default=str(ROOT / "manifests/confirmatory_400_genes.tsv"))
    ap.add_argument("--gene-ids-dir", default=str(ROOT / "manifests/confirmatory_shard_genes"))
    ap.add_argument("--task-manifest", default=str(ROOT / "manifests/confirmatory_task_manifest.tsv"))
    args = ap.parse_args()

    target_genes = pd.read_csv(args.genes_tsv, sep="\t")
    target_ids = set(target_genes["gene_id"])
    gene_ids_dir = Path(args.gene_ids_dir)
    gene_ids_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for model in ("enformer", "borzoi", "alphagenome"):
        compute = pd.read_csv(ROOT / f"stats/{model}_per_gene_compute.tsv.gz", sep="\t")
        compute = compute[compute["gene_id"].isin(target_ids)]
        if len(compute) != len(target_ids):
            raise RuntimeError(f"{model}: expected {len(target_ids)} genes in per_gene_compute, got {len(compute)}")

        total_passes = compute["total_passes"].sum()
        est_hours_1gpu = total_passes * MEASURED_RATE_S[model] / 3600
        n_shards = max(1, round(est_hours_1gpu / TARGET_HOURS_PER_SHARD))

        items = list(zip(compute["gene_id"], compute["total_passes"]))
        bins = lpt_bins(items, n_shards)
        cost_by_gene = dict(items)

        for shard_idx, gene_ids in enumerate(bins):
            if not gene_ids:
                continue
            shard_file = gene_ids_dir / f"{model}_shard{shard_idx:02d}.txt"
            shard_file.write_text("\n".join(gene_ids) + "\n")
            shard_total_passes = sum(cost_by_gene[g] for g in gene_ids)
            est_hours = shard_total_passes * MEASURED_RATE_S[model] / 3600
            tasks.append(
                {
                    "model": model,
                    "shard_index": shard_idx,
                    "gene_ids_file": str(shard_file),
                    "n_genes": len(gene_ids),
                    "total_passes": shard_total_passes,
                    "est_hours": round(est_hours, 2),
                }
            )

    with open(args.task_manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(tasks[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(tasks)

    print(f"wrote {len(tasks)} tasks to {args.task_manifest}")
    df = pd.DataFrame(tasks)
    print(df.groupby("model")["est_hours"].agg(["count", "sum", "max"]).rename(
        columns={"count": "n_shards", "sum": "total_gpu_hours", "max": "longest_shard_hours"}
    ).to_string())


if __name__ == "__main__":
    main()
