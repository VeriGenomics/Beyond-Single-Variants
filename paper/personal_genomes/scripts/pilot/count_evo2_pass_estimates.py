#!/usr/bin/env python3
"""CPU-only pass-count estimate for the 500-gene Evo2 run at its frozen
16,384bp window: n_unique_gene_variant_pairs (isolated deltas) and
n_unique_full_haplotypes (full-haplotype passes) per gene, for pass-balanced
sharding -- same purpose as stats/{model}_per_gene_compute.tsv.gz for the
other four models, which was never computed for Evo2 (Evo2 wasn't part of
the original whole-genome feasibility job). No model inference here.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_common import ChromReader, load_samples  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WIDTH = 16_384


def main() -> None:
    genes = pd.read_csv(ROOT / "manifests/combined_500_genes.tsv", sep="\t", dtype={"chromosome": str})
    assert len(genes) == 500
    samples = load_samples()
    reader = ChromReader()

    rows = []
    t0 = time.time()
    for gi, gene in genes.iterrows():
        data = reader.build_gene_data(gene["chromosome"], int(gene["TSS"]), WIDTH, samples)
        n_unique_haps = len({v for v in data.hap_variants.values() if v})
        total_passes = len(data.variants) + n_unique_haps + 1  # +1 reference pass
        rows.append(
            {
                "gene_id": gene["gene_id"],
                "gene_symbol": gene["gene_symbol"],
                "n_unique_snvs": len(data.variants),
                "n_unique_haplotypes": n_unique_haps,
                "isolated_snv_passes": len(data.variants),
                "full_haplotype_passes": n_unique_haps,
                "total_passes": total_passes,
            }
        )
        if (gi + 1) % 50 == 0:
            print(f"{gi + 1}/500 genes counted ({time.time() - t0:.1f}s elapsed)", flush=True)

    df = pd.DataFrame(rows)
    out_path = ROOT / "stats/evo2_per_gene_compute.tsv.gz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, sep="\t", index=False, compression="gzip")
    print(f"\nwrote {out_path}")
    print(df["total_passes"].describe())
    print(f"total forward passes across 500 genes: {df['total_passes'].sum():,}")


if __name__ == "__main__":
    main()
