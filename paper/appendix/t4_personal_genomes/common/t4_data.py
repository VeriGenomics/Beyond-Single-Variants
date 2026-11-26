"""Shared, read-only access to the T4 data (validated by 01_initial_qc/).

Arrays are aligned as (genes, individuals) with genes in the order of figure6_common_300_genes.tsv and
individuals in the order of samples.txt (identical to the expression-matrix order).
"""

from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


from scipy.stats import spearmanr  # noqa: F401  (scipy before pandas in these envs)

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SG = Path(str(_PROJECT_ROOT / "sasse2023_fig1c_reproduction"))
BASE = Path(str(_PT / "t4_personal_genomes"))

MODELS = ["enformer", "borzoi", "alphagenome", "nt", "evo2"]
LABEL = {"enformer": "Enformer", "borzoi": "Borzoi", "alphagenome": "AlphaGenome", "nt": "NT", "evo2": "Evo 2"}
# Reference categorical palette (dataviz skill, slots 1-5 in fixed order).
COLOR = {"enformer": "#2a78d6", "borzoi": "#eb6834", "alphagenome": "#1baf7a", "nt": "#eda100", "evo2": "#e87ba4"}
WIDTH = {"enformer": 393_216, "borzoi": 524_288, "alphagenome": 131_072, "evo2": 16_384, "nt": 12_282}
# Numerical noise floor of I = P_full - P_add, measured in 01_initial_qc as the max |I| among individuals whose
# haplotypes carry <= 1 variant each (no interaction possible). Enformer/Borzoi: not testable (no such
# individuals); AlphaGenome: 12 testable rows, all exactly 0.
NUM_FLOOR = {"enformer": 0.0, "borzoi": 0.0, "alphagenome": 0.0, "nt": 2.57e-5, "evo2": 1.63e-5}


@dataclass
class T4:
    genes: pd.DataFrame          # 300 rows: gene_id, symbol, chromosome, TSS, burden columns
    samples: list[str]
    y: np.ndarray                # (G, N) GEUVADIS PEER-normalised expression
    full: dict[str, np.ndarray]  # model -> (G, N) P_full
    add: dict[str, np.ndarray]   # model -> (G, N) P_add
    pref: dict[str, np.ndarray]  # model -> (G,) P_ref
    nhap: dict[str, np.ndarray]  # model -> (G, N, 2) variants per haplotype

    def inter(self, m: str) -> np.ndarray:
        return self.full[m] - self.add[m]


def load() -> T4:
    genes = pd.read_csv(SG / "pilot_results/final/figure6_common_300_genes.tsv", sep="\t", dtype={"chromosome": str})
    meta = pd.read_csv(SG / "manifests/genes.tsv", sep="\t")[["gene_id", "gene_symbol", "strand"]]
    genes = genes.merge(meta, on="gene_id", how="left", validate="one_to_one")
    samples = [s.strip() for s in (SG / "source_repo/consensus/samples.txt").read_text().splitlines() if s.strip()]
    expr = pd.read_csv(SG / "expression/geuvadis_peer_normalized.csv", index_col=0)
    keys = genes["gene_symbol"].str.lower()
    y = expr.loc[samples, keys].to_numpy(dtype=float).T
    per = pd.read_csv(SG / "pilot_results/final/all5_per_individual.tsv.gz", sep="\t")
    per = per[per["gene_id"].isin(set(genes["gene_id"]))]
    full, add, pref, nhap = {}, {}, {}, {}
    gidx = pd.Index(genes["gene_id"])
    sidx = pd.Index(samples)
    for m in MODELS:
        x = per[per["model"] == m]
        gi = gidx.get_indexer(x["gene_id"])
        si = sidx.get_indexer(x["sample_id"])
        assert (gi >= 0).all() and (si >= 0).all() and len(x) == len(gidx) * len(sidx)
        for name, col, store in [("full", "P_full", full), ("add", "P_add", add)]:
            a = np.full((len(gidx), len(sidx)), np.nan)
            a[gi, si] = x[col].to_numpy()
            assert np.isfinite(a).all()
            store[m] = a
        p = np.full(len(gidx), np.nan)
        p[gi] = x["P_ref"].to_numpy()
        pref[m] = p
        h = np.zeros((len(gidx), len(sidx), 2), dtype=int)
        h[gi, si, 0] = x["n_variants_hap0"].to_numpy()
        h[gi, si, 1] = x["n_variants_hap1"].to_numpy()
        nhap[m] = h
    return T4(genes=genes, samples=samples, y=y, full=full, add=add, pref=pref, nhap=nhap)


def gene_variant_counts() -> pd.DataFrame:
    """Unique segregating SNVs inside each model's window (from the T4 per-gene summary)."""
    s = pd.read_csv(SG / "pilot_results/final/all5_gene_summary.tsv", sep="\t")
    return s[["model", "gene_id", "n_variants", "n_unique_haplotypes"]]


def cis_pair_burden() -> pd.DataFrame | None:
    p = BASE / "common/results/per_gene_cis_pair_burden.tsv"
    return pd.read_csv(p, sep="\t") if p.exists() else None


def low_variance_mask(t: T4, m: str) -> np.ndarray:
    """Genes whose across-individual SD of P_full is < 10x the model's numerical noise floor."""
    return t.full[m].std(axis=1, ddof=1) < 10 * NUM_FLOOR[m]
