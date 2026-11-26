#!/usr/bin/env python3
"""Per model x gene x individual variant burden inside each model's own input window (300 T4 genes).

Uses the same variant definition as the T4 scoring code (biallelic SNVs with >=1 ALT carrier among the
421 individuals, missing genotype = reference; QC 01 showed there are no missing or unphased calls) and the
same TSS-centred windows. Counts:
  n_hap0, n_hap1              variants on each haplotype (must equal the stored n_variants_hap0/1; asserted)
  cis_pairs                   same-haplotype variant pairs, C(n_hap0,2) + C(n_hap1,2)
  cis_pairs_le1kb/_le10kb     same-haplotype pairs whose positions are <= 1 kb / <= 10 kb apart
Read-only on inputs; writes common/results/.
"""

from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

SG = Path(str(_PROJECT_ROOT / "sasse2023_fig1c_reproduction"))
OUT = Path(str(_PT / "t4_personal_genomes/common/results"))
WIDTH = {"enformer": 393_216, "borzoi": 524_288, "alphagenome": 131_072, "evo2": 16_384, "nt": 12_282}
DISTS = (1_000, 10_000)


def window(tss: int, width: int) -> tuple[int, int]:
    start = tss - 1 - width // 2
    return start, start + width


def pairs_within(pos: np.ndarray, d: int) -> int:
    if len(pos) < 2:
        return 0
    j = np.searchsorted(pos, pos + d, side="right")
    return int((j - np.arange(len(pos)) - 1).sum())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    genes = pd.read_csv(SG / "pilot_results/final/figure6_common_300_genes.tsv", sep="\t", dtype={"chromosome": str})
    samples = [s.strip() for s in (SG / "source_repo/consensus/samples.txt").read_text().splitlines() if s.strip()]
    stored = pd.read_csv(SG / "pilot_results/final/all5_per_individual.tsv.gz", sep="\t",
                         usecols=["model", "gene_id", "sample_id", "n_variants_hap0", "n_variants_hap1"])
    stored = stored[stored["gene_id"].isin(set(genes["gene_id"]))].set_index(["model", "gene_id", "sample_id"]).sort_index()
    rows = []
    vcfs: dict[str, pysam.VariantFile] = {}
    for gi, gene in genes.iterrows():
        chrom, tss, gid = gene["chromosome"], int(gene["TSS"]), gene["gene_id"]
        cnum = chrom.removeprefix("chr")
        if cnum not in vcfs:
            vcfs[cnum] = pysam.VariantFile(str(next((SG / "genotypes/indexed").glob(f"GEUVADIS.{chrom}.*.genotypes.vcf.gz"))))
        vcf = vcfs[cnum]
        hs = list(vcf.header.samples)
        order = np.array([hs.index(s) for s in samples])
        s0, e0 = window(tss, max(WIDTH.values()))
        pos_l, gt_l = [], []
        for rec in vcf.fetch(cnum, max(s0, 0), e0):
            line = str(rec).rstrip("\n")
            f = line.split("\t", 9)  # f[9] = all sample columns
            if "," in f[4] or len(f[3]) != 1 or len(f[4]) != 1:
                continue
            if not f[8].startswith("GT"):
                sys.exit(f"unexpected FORMAT {f[8]}")
            # Every sample field starts with the 3-character phased GT 'a|b' (QC 01: no missing/unphased calls).
            arr = np.frombuffer(f[9].encode(), dtype="S1")
            starts = np.r_[0, np.flatnonzero(arr == b"\t") + 1]
            if len(starts) != len(hs) or not (arr[starts + 1] == b"|").all():
                sys.exit(f"unexpected genotype layout at {chrom}:{f[1]}")
            g = np.stack([arr[starts] == b"1", arr[starts + 2] == b"1"], axis=1)
            pos_l.append(int(f[1]))
            gt_l.append(g[order])
        pos_all = np.array(pos_l)
        G = np.stack(gt_l, axis=2) if gt_l else np.zeros((421, 2, 0), bool)  # (421, 2, V)
        for model, w in WIDTH.items():
            ws, we = window(tss, w)
            keep = (pos_all - 1 >= ws) & (pos_all - 1 < we) & G.any(axis=(0, 1))
            pos, H = pos_all[keep], G[:, :, keep]
            for i, s in enumerate(samples):
                rec = {"model": model, "gene_id": gid, "sample_id": s}
                tot = {"cis_pairs": 0, "cis_pairs_le1kb": 0, "cis_pairs_le10kb": 0}
                for c in (0, 1):
                    p = pos[H[i, c]]
                    rec[f"n_hap{c}"] = len(p)
                    tot["cis_pairs"] += len(p) * (len(p) - 1) // 2
                    tot["cis_pairs_le1kb"] += pairs_within(p, DISTS[0])
                    tot["cis_pairs_le10kb"] += pairs_within(p, DISTS[1])
                rec.update(tot)
                rows.append(rec)
            st = stored.loc[(model, gid)]
            got = pd.DataFrame(rows[-421:]).set_index("sample_id").loc[st.index]
            if not ((got["n_hap0"].to_numpy() == st["n_variants_hap0"].to_numpy()).all()
                    and (got["n_hap1"].to_numpy() == st["n_variants_hap1"].to_numpy()).all()):
                sys.exit(f"variant-count mismatch for {model} {gid}")
        print(f"{gi + 1}/300 {gid} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_individual_cis_pair_burden.tsv.gz", sep="\t", index=False, compression="gzip")
    gene_level = df.groupby(["model", "gene_id"]).agg(
        mean_variants_per_haplotype=("n_hap0", lambda s: np.nan),  # filled below
        mean_cis_pairs=("cis_pairs", "mean"), mean_cis_pairs_le1kb=("cis_pairs_le1kb", "mean"),
        mean_cis_pairs_le10kb=("cis_pairs_le10kb", "mean")).reset_index()
    mv = df.assign(m=(df["n_hap0"] + df["n_hap1"]) / 2).groupby(["model", "gene_id"])["m"].mean()
    gene_level["mean_variants_per_haplotype"] = mv.to_numpy()
    gene_level.to_csv(OUT / "per_gene_cis_pair_burden.tsv", sep="\t", index=False)
    print("all variant counts match the stored T4 counts; wrote", OUT)


if __name__ == "__main__":
    main()
