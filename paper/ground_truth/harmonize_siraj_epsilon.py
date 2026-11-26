#!/usr/bin/env python
"""Convert Siraj et al.'s released pairwise interaction effect to the ref/alt convention.

Siraj et al. release the interaction effect (`haplos_ints.txt.gz`, column `diff`) after recoding
the alleles of each pair by measured activity order: the lowest-activity haplotype becomes the
reference category. Relative to the ref/alt contrast that every model predicts,

    epsilon = log2Skew(AB) - log2Skew(A) - log2Skew(B) + log2Skew(REF)      (REF fixed at 0),

the released value has the same sign when the lowest haplotype is REF or AB and the opposite sign
when it is A or B (82 of 178 released pairs; 64 of the 143 T2 pairs). This script recomputes the
lowest haplotype exactly as Siraj's R code does, applies the sign, and checks that the result
equals the ref/alt contrast of the released per-haplotype log2Skew metas.

Input  : a pair-level table with columns variant1_hg19, variant2_hg19, cell_type and the released
         epsilon in `mpra_epsilon` (missing for pairs without a released value), and Siraj's
         haplos_ints.txt.gz (Zenodo 10.5281/zenodo.15297965).
Output : the same table with `mpra_epsilon` replaced by the ref/alt value, the released value kept
         in `mpra_epsilon_siraj_released`, and `siraj_recode_sign` (+1 / -1).

The benchmark's `data/harmonized/siraj_pair_level_table.hg38.tsv.gz` is the output of this step.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def harmonize(pairs: pd.DataFrame, haplos_ints: pd.DataFrame) -> pd.DataFrame:
    if "mpra_epsilon_siraj_released" in pairs.columns:
        raise SystemExit("table is already harmonized")
    hi = haplos_ints.copy()
    for c in ["v1", "v2"]:
        hi[c] = hi[c].str.replace("chr:", "chr", regex=False)
    out = pairs.copy()
    out["mpra_epsilon_siraj_released"] = pd.to_numeric(out["mpra_epsilon"], errors="coerce")
    has = out["mpra_epsilon_siraj_released"].notna()
    m = out.loc[has, ["variant1_hg19", "variant2_hg19", "cell_type", "mpra_epsilon_siraj_released"]].reset_index().merge(
        hi[["v1", "v2", "cell_type", "diff", "lowest_source",
            "altalt_log2Skew_meta", "altref_log2Skew_meta", "refalt_log2Skew_meta"]],
        left_on=["variant1_hg19", "variant2_hg19", "cell_type"], right_on=["v1", "v2", "cell_type"],
        how="left", validate="one_to_one")
    if m["diff"].isna().any():
        raise SystemExit(f"{int(m['diff'].isna().sum())} released rows not found in haplos_ints")
    if not np.allclose(m["diff"], m["mpra_epsilon_siraj_released"], atol=1e-12, rtol=0):
        raise SystemExit("released mpra_epsilon differs from haplos_ints `diff`")

    # Siraj's rule (code/fig3/haplos_preprocess.R): REF fixed at 0; case_when order aa, ar, ra, rr.
    vals = m[["altalt_log2Skew_meta", "altref_log2Skew_meta", "refalt_log2Skew_meta"]].to_numpy(float)
    lowest = np.minimum(vals.min(axis=1), 0.0)
    src = np.where(vals[:, 0] == lowest, "aa", np.where(vals[:, 1] == lowest, "ar",
                   np.where(vals[:, 2] == lowest, "ra", "rr")))
    if not (src == m["lowest_source"].to_numpy()).all():
        raise SystemExit("recomputed lowest haplotype differs from Siraj's `lowest_source`")
    sign = np.where(np.isin(src, ["ar", "ra"]), -1, 1)
    refalt = sign * m["mpra_epsilon_siraj_released"].to_numpy()
    contrast = vals[:, 0] - vals[:, 1] - vals[:, 2]
    if np.abs(refalt - contrast).max() > 1e-12:
        raise SystemExit("sign x released epsilon != ref/alt contrast of the log2Skew metas")

    out["siraj_recode_sign"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[m["index"], "siraj_recode_sign"] = sign
    out.loc[m["index"], "mpra_epsilon"] = refalt
    print(f"harmonized {len(m)} released values; {int((sign == -1).sum())} sign flips")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, help="pair-level table with released mpra_epsilon")
    ap.add_argument("--haplos-ints", required=True, help="Siraj haplos_ints.txt.gz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pairs = pd.read_csv(a.pairs, sep="\t", low_memory=False)
    hi = pd.read_csv(a.haplos_ints, sep="\t", low_memory=False)
    harmonize(pairs, hi).to_csv(a.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
