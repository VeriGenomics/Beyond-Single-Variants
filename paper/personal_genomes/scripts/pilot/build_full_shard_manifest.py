#!/usr/bin/env python3
"""Build a pass-count-balanced shard plan for the full 100-gene pilot.

Uses the exact per-gene forward-pass counts already computed by the
completed whole-genome feasibility job (stats/{model}_per_gene_compute.tsv.gz)
rather than splitting genes into equal-sized chunks, since per-gene compute
varies ~3x within the pilot set (this matters most for Enformer, the slowest
model). Assigns genes to shards via greedy longest-processing-time-first
bin-packing, then dispatches a single flat SLURM array task manifest that
run_pilot_full.sbatch reads by array-index line number.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# Empirically measured seconds/forward-pass from the 2-gene smoke test.
MEASURED_RATE_S = {"enformer": 0.507, "borzoi": 0.276, "alphagenome": 0.190}
NUM_SHARDS = {"enformer": 14, "borzoi": 10, "alphagenome": 4}


def lpt_bins(items: list[tuple[str, int]], n_bins: int) -> list[list[str]]:
    """Longest-processing-time-first greedy bin packing."""
    bins: list[list[str]] = [[] for _ in range(n_bins)]
    loads = [0] * n_bins
    for gene_id, cost in sorted(items, key=lambda x: -x[1]):
        i = min(range(n_bins), key=lambda k: loads[k])
        bins[i].append(gene_id)
        loads[i] += cost
    return bins


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-genes-tsv", default=str(ROOT / "manifests/pilot_100_genes.tsv"))
    ap.add_argument("--gene-ids-dir", default=str(ROOT / "manifests/pilot_full_shard_genes"))
    ap.add_argument("--task-manifest", default=str(ROOT / "manifests/pilot_full_task_manifest.tsv"))
    args = ap.parse_args()

    pilot = pd.read_csv(args.pilot_genes_tsv, sep="\t")
    pilot_ids = set(pilot["gene_id"])
    gene_ids_dir = Path(args.gene_ids_dir)
    gene_ids_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for model in ("enformer", "borzoi", "alphagenome"):
        compute = pd.read_csv(ROOT / f"stats/{model}_per_gene_compute.tsv.gz", sep="\t")
        compute = compute[compute["gene_id"].isin(pilot_ids)]
        if len(compute) != len(pilot_ids):
            raise RuntimeError(f"{model}: expected {len(pilot_ids)} pilot genes in per_gene_compute, got {len(compute)}")

        n_shards = NUM_SHARDS[model]
        items = list(zip(compute["gene_id"], compute["total_passes"]))
        bins = lpt_bins(items, n_shards)
        cost_by_gene = dict(items)

        for shard_idx, gene_ids in enumerate(bins):
            if not gene_ids:
                continue
            shard_file = gene_ids_dir / f"{model}_shard{shard_idx:02d}.txt"
            shard_file.write_text("\n".join(gene_ids) + "\n")
            total_passes = sum(cost_by_gene[g] for g in gene_ids)
            est_hours = total_passes * MEASURED_RATE_S[model] / 3600
            tasks.append(
                {
                    "model": model,
                    "shard_index": shard_idx,
                    "gene_ids_file": str(shard_file),
                    "n_genes": len(gene_ids),
                    "total_passes": total_passes,
                    "est_hours": round(est_hours, 2),
                }
            )

    with open(args.task_manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(tasks[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(tasks)

    print(f"wrote {len(tasks)} tasks to {args.task_manifest}")
    by_model = pd.DataFrame(tasks).groupby("model")
    print(by_model["est_hours"].agg(["count", "sum", "max"]))


if __name__ == "__main__":
    main()
