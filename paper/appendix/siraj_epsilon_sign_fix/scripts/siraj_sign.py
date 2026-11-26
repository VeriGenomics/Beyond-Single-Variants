"""Siraj released-epsilon sign harmonisation: shared helpers.

Siraj et al. 2026 release their pairwise interaction effect (`haplos_ints.txt.gz` column `diff`,
= this benchmark's `mpra_epsilon`) after recoding alleles by measured activity order
(code/fig3/haplos_preprocess.R, "recode alleles as increasing/decreasing relative to baseline";
Methods "we recoded the alleles ... with lowest activity as the reference category"):
    diff = log2Skew(inc,inc) - [log2Skew(inc,dec) + log2Skew(dec,inc)]
which equals  +(aa - ar - ra + rr)  when the lowest-activity haplotype is rr or aa, and
              -(aa - ar - ra + rr)  when it is ar or ra.
Every model in the benchmark predicts the ref/alt contrast S11 - S10 - S01 + S00, which is also the
paper's stated definition (eps = y_AB - y_A - y_B + y_REF) and Abell's released definition.
Harmonised value:  mpra_epsilon (ref/alt) = siraj_recode_sign * released diff.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = _PT  # prediction-table tree
FIX = ROOT / "siraj_epsilon_sign_fix"
SIGN_TABLE = FIX / "siraj_official_epsilon_sign_table.tsv"
HAPLOS_INTS = FIX / "inputs" / "haplos_ints.txt.gz"
GT = ROOT / "pair_haplotype" / "zero_shot" / "siraj" / "ground_truth" / "siraj_pair_level_table.hg38.tsv"
CT_NORM = {"HEPG2": "HepG2", "SKNSH": "SK-N-SH", "HepG2": "HepG2", "SK-N-SH": "SK-N-SH", "K562": "K562", "HCT116": "HCT116", "A549": "A549"}
MISSING = {"", "NA", "nan", "NaN", "None", "<NA>"}


def stable_pair_id(a: str, b: str) -> str:
    """Hashed pair id used by the NT/Evo2 linear-probing tables (paper/linear_probing)."""
    return f"siraj_pair_{hashlib.sha256('||'.join(sorted((a, b))).encode()).hexdigest()[:20]}"


def build_sign_table(gt: pd.DataFrame) -> pd.DataFrame:
    """One row per ground-truth row carrying a released epsilon. `gt` must hold the RELEASED values
    (column mpra_epsilon_siraj_released if already harmonised, else mpra_epsilon)."""
    rel_col = "mpra_epsilon_siraj_released" if "mpra_epsilon_siraj_released" in gt.columns else "mpra_epsilon"
    g = gt.copy()
    g["pair_row_id"] = [f"siraj_pair_{i:05d}" for i in range(len(g))]
    g["released"] = pd.to_numeric(g[rel_col], errors="coerce")
    g = g[g["released"].notna()].copy()
    hi = pd.read_csv(HAPLOS_INTS, sep="\t")
    hi["v1"] = hi["v1"].str.replace("chr:", "chr", regex=False)
    hi["v2"] = hi["v2"].str.replace("chr:", "chr", regex=False)
    m = g.merge(hi[["v1", "v2", "cell_type", "diff", "lowest_source", "altref_log2Skew_meta", "refalt_log2Skew_meta",
                    "altalt_log2Skew_meta"]],
                left_on=["variant1_hg19", "variant2_hg19", "cell_type"], right_on=["v1", "v2", "cell_type"],
                how="left", validate="one_to_one")
    if m["diff"].isna().any():
        raise SystemExit(f"{int(m['diff'].isna().sum())} released rows not found in haplos_ints")
    if not np.allclose(m["diff"], m["released"], atol=1e-12, rtol=0):
        raise SystemExit("released mpra_epsilon != Siraj haplos_ints diff")
    # recompute Siraj's lowest_source exactly as their R code (refref fixed at 0; case_when order aa, ar, ra, rr)
    vals = m[["altalt_log2Skew_meta", "altref_log2Skew_meta", "refalt_log2Skew_meta"]].to_numpy(float)
    lowest = np.minimum(vals.min(axis=1), 0.0)
    src = np.where(vals[:, 0] == lowest, "aa", np.where(vals[:, 1] == lowest, "ar", np.where(vals[:, 2] == lowest, "ra", "rr")))
    if not (src == m["lowest_source"].to_numpy()).all():
        raise SystemExit("recomputed lowest_source differs from Siraj's")
    m["siraj_recode_sign"] = np.where(np.isin(src, ["ar", "ra"]), -1, 1)
    m["refalt_contrast_siraj_meta"] = vals[:, 0] - vals[:, 1] - vals[:, 2]
    m["mpra_epsilon_refalt"] = m["siraj_recode_sign"] * m["released"]
    err = np.abs(m["mpra_epsilon_refalt"] - m["refalt_contrast_siraj_meta"]).max()
    if err > 1e-12:
        raise SystemExit(f"sign * released != ref/alt contrast (max err {err})")
    m["cell_type_norm"] = m["cell_type"].map(CT_NORM)
    m["hashed_pair_id"] = [stable_pair_id(a, b) for a, b in zip(m["variant1"], m["variant2"])]
    out = m[["pair_row_id", "hashed_pair_id", "variant1", "variant2", "cell_type", "cell_type_norm", "variant1_hg19",
             "variant2_hg19", "lowest_source", "siraj_recode_sign", "released", "mpra_epsilon_refalt",
             "refalt_contrast_siraj_meta"]].rename(columns={"released": "mpra_epsilon_siraj_released"})
    if out[["variant1", "variant2"]].duplicated().any():
        raise SystemExit("more than one released row per pair")
    return out


def load_sign_table() -> pd.DataFrame:
    return pd.read_csv(SIGN_TABLE, sep="\t")


def sign_maps(st: pd.DataFrame) -> dict:
    s = st["siraj_recode_sign"].astype(int).to_numpy()
    rel = st["mpra_epsilon_siraj_released"].to_numpy(float)
    return {
        "pair_row_id": {k: (v, r) for k, v, r in zip(st["pair_row_id"], s, rel)},
        "variant_cell": {(a, b, c): (v, r) for a, b, c, v, r in zip(st["variant1"], st["variant2"], st["cell_type_norm"], s, rel)},
        "variant_pair": {(a, b): (v, r) for a, b, v, r in zip(st["variant1"], st["variant2"], s, rel)},
        "hashed_pair_id": {k: (v, r) for k, v, r in zip(st["hashed_pair_id"], s, rel)},
    }


def flip_str(x: str) -> str:
    """Exact sign flip on the text representation (keeps every digit)."""
    if x in MISSING:
        return x
    if x.startswith("-"):
        return x[1:]
    return x[1:] if x.startswith("+") else "-" + x


def harmonise_frame(df: pd.DataFrame, cols: list[str], key: str, maps: dict) -> pd.DataFrame:
    """df read with dtype=str, keep_default_na=False. For each measured column in `cols`:
    keep the released text in <col>_siraj_released, write sign*released into <col>, and add
    siraj_recode_sign. Every non-missing measured value must map to a released row whose value equals it."""
    if key == "pair_row_id":
        keys = list(df["pair_id"])
    elif key == "variant_cell":
        keys = list(zip(df["variant1"], df["variant2"], df["cell_type"].map(lambda c: CT_NORM.get(c, c))))
    elif key == "variant_pair":
        keys = list(zip(df["variant1"], df["variant2"]))
    elif key == "hashed_pair_id":
        keys = list(df["pair_id"])
    else:
        raise ValueError(key)
    mp = maps[key]
    sign = np.zeros(len(df), dtype=int)
    present = np.zeros(len(df), dtype=bool)
    for col in cols:
        present |= ~df[col].isin(MISSING).to_numpy()
    for i in np.where(present)[0]:
        hit = mp.get(keys[i])
        if hit is None:
            raise SystemExit(f"measured value without a released row: key={keys[i]}")
        sign[i] = hit[0]
        for col in cols:
            v = df[col].iat[i]
            if v not in MISSING and abs(float(v) - hit[1]) > 1e-9:
                raise SystemExit(f"{col} value {v} != released {hit[1]} for key {keys[i]} (mapping error)")
    out = df.copy()
    for col in cols:
        released = out[col].copy()
        new = [flip_str(v) if s == -1 else v for v, s in zip(released, sign)]
        pos = out.columns.get_loc(col)
        out[col] = new
        out.insert(pos + 1, f"{col}_siraj_released", released)
    pos = out.columns.get_loc(f"{cols[-1]}_siraj_released")
    out.insert(pos + 1, "siraj_recode_sign", np.where(present, sign.astype(str), ""))
    return out
