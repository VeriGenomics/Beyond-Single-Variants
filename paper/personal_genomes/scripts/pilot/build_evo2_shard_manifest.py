#!/usr/bin/env python3
"""Pass-count-balanced shard plan for the 500-gene Evo2 run at its frozen
16,384bp window, using stats/evo2_per_gene_compute.tsv.gz (real measured
per-gene pass counts, not an extrapolation) -- same LPT bin-packing method
as the other four models.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TARGET_HOURS_PER_SHARD = 4.0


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
    ap.add_argument("--genes-tsv", default=str(ROOT / "manifests/combined_500_genes.tsv"))
    ap.add_argument("--compute-tsv", default=str(ROOT / "stats/evo2_per_gene_compute.tsv.gz"))
    ap.add_argument("--seconds-per-pass", type=float, required=True, help="measured rate to size shards with")
    ap.add_argument("--gene-ids-dir", default=str(ROOT / "manifests/evo2_shard_genes"))
    ap.add_argument("--task-manifest", default=str(ROOT / "manifests/evo2_task_manifest.tsv"))
    args = ap.parse_args()

    genes = pd.read_csv(args.genes_tsv, sep="\t")
    assert len(genes) == 500
    compute = pd.read_csv(args.compute_tsv, sep="\t")
    assert len(compute) == 500
    assert set(compute["gene_id"]) == set(genes["gene_id"])

    gene_ids_dir = Path(args.gene_ids_dir)
    gene_ids_dir.mkdir(parents=True, exist_ok=True)

    total_passes = compute["total_passes"].sum()
    est_hours_1gpu = total_passes * args.seconds_per_pass / 3600
    n_shards = max(1, round(est_hours_1gpu / TARGET_HOURS_PER_SHARD))

    items = list(zip(compute["gene_id"], compute["total_passes"]))
    bins = lpt_bins(items, n_shards)
    cost_by_gene = dict(items)

    tasks = []
    for shard_idx, gene_ids in enumerate(bins):
        if not gene_ids:
            continue
        shard_file = gene_ids_dir / f"evo2_shard{shard_idx:02d}.txt"
        shard_file.write_text("\n".join(gene_ids) + "\n")
        shard_total = sum(cost_by_gene[g] for g in gene_ids)
        est_hours = shard_total * args.seconds_per_pass / 3600
        tasks.append(
            {"model": "evo2", "shard_index": shard_idx, "gene_ids_file": str(shard_file),
             "n_genes": len(gene_ids), "total_passes": shard_total, "est_hours": round(est_hours, 2)}
        )

    with open(args.task_manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(tasks[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(tasks)

    df = pd.DataFrame(tasks)
    print(f"total_passes={total_passes:,} seconds_per_pass={args.seconds_per_pass} -> est_1gpu_hours={est_hours_1gpu:.1f}")
    print(f"wrote {len(tasks)} shards to {args.task_manifest}")
    print(f"n_shards={len(tasks)} total_gpu_hours={df['est_hours'].sum():.1f} longest_shard_hours={df['est_hours'].max():.2f}")


if __name__ == "__main__":
    main()
