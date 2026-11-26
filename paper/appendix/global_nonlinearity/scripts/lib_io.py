"""Shared paths / IO helpers for the global-nonlinearity analysis."""
from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

GN = _PT / "global_nonlinearity"                 # working directory (inputs/, results/, figures/, tables/)
W = _PROJECT_ROOT
CFG = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config" / "config.yaml"))
SEED = int(CFG["seed"])
RES = GN / "results"
FIG = GN / "figures"
TAB = GN / "tables"
for d in (RES, FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

HAPS = ["00", "10", "01", "11"]                   # REF/REF, ALT/REF, REF/ALT, ALT/ALT (variant1 allele first)
SIRAJ_HAP_COL = {"00": "refref", "10": "altref", "01": "refalt", "11": "altalt"}
CT_CANON = {"HEPG2": "HepG2", "SKNSH": "SK-N-SH", "K562": "K562", "HCT116": "HCT116", "A549": "A549",
            "HepG2": "HepG2", "SK-N-SH": "SK-N-SH", "GM12878": "GM12878"}


def p(key: str) -> Path:
    """Resolve a config path: `pt:` = $PREDICTION_TABLES, `code:` = repo paper/, otherwise $PROJECT_ROOT."""
    v = CFG["paths"][key]
    if v.startswith("pt:"):
        return _PT / v[3:]
    if v.startswith("code:"):
        return _PAPER / v[5:]
    return W / v


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(m)
    return m


def hg19_key(v: pd.Series) -> pd.Series:
    return v.astype(str).str.replace("chr:", "", regex=False).str.replace("chr", "", regex=False)


class UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def locus_components(v1: pd.Series, v2: pd.Series, extra_groups: dict | None, proximity_bp: int) -> np.ndarray:
    """Connected components over variants: pair edges, shared frozen locus groups, and proximity on a chromosome."""
    uf = UnionFind()
    for a, b in zip(v1, v2):
        uf.union(a, b)
    if extra_groups:
        first = {}
        for v, g in extra_groups.items():
            if g in first:
                uf.union(first[g], v)
            else:
                first[g] = v
    allv = pd.unique(pd.concat([v1, v2]))
    sp = pd.Series(allv).str.split(":", expand=True)
    df = pd.DataFrame({"v": allv, "chrom": sp[0], "pos": sp[1].astype(int)}).sort_values(["chrom", "pos"])
    for _, d in df.groupby("chrom"):
        vs, ps = d["v"].to_numpy(), d["pos"].to_numpy()
        for i in range(1, len(vs)):
            if ps[i] - ps[i - 1] < proximity_bp:
                uf.union(vs[i - 1], vs[i])
    roots = [uf.find(a) for a in v1]
    codes, _ = pd.factorize(pd.Series(roots))
    return codes


def assign_folds(groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Greedy size-balanced assignment of whole groups to folds (largest first, random tie order)."""
    rng = np.random.default_rng(seed)
    g, cnt = np.unique(groups, return_counts=True)
    order = np.lexsort((rng.random(len(g)), -cnt))
    load = np.zeros(n_folds)
    gf = {}
    for i in order:
        f = int(np.argmin(load + rng.random(n_folds) * 1e-6))
        gf[g[i]] = f
        load[f] += cnt[i]
    return np.array([gf[x] for x in groups])
