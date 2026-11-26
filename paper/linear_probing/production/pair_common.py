"""Production-only pair (four-haplotype) extraction helpers -- Task 2, single-to-pair transfer.

Self-contained, does not modify any canonical/shared file. Reuses the
UNMODIFIED scripts/lib/sequence_utils.py::build_pair() (already validated four-haplotype
construction with ref-checks and single-edit assertions -- see that module's docstring) and
extraction_common.py's pool_weighted/pool_weighted_torch (same overlap-weighted pooling rule as
singles, just applied over a two-variant window instead of one).

Ground truth sources (neither shipped in the frozen package):
  - Abell: labels/abell_pair_labels.tsv.gz (already in the package, 2,038 pairs).
  - Siraj: NOT in the shared package. Found at
    ${PROJECT_ROOT}/siraj_pair_level_table.hg38.tsv (9,988 rows; the
    178/180 significant pairs are exactly those with a non-null mpra_epsilon). This is the
    harmonized pair-level table released in data/harmonized/.

Pooling window generalization: singles pool over [pos-99, pos+100] (PROBING_PROTOCOL.yaml sec 4).
PROBING_PROTOCOL.yaml defines no pair-specific window. This module uses the natural two-variant
generalization: [min(pos1,pos2)-99, max(pos1,pos2)+100] -- reduces exactly to the single-variant
window as distance -> 0, and both datasets' pair distances (Siraj max 139bp, Abell max 74bp) keep
this window far short of the model context length in every case. This assumption is explicit here
and should be flagged for review, exactly like the Kircher qc_pass reconstruction was.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PKG_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_ROOT = PKG_ROOT  # merged package root: labels/, splits/, scripts/lib/
sys.path.insert(0, str(CANONICAL_ROOT / "scripts" / "lib"))

from sequence_utils import build_pair  # noqa: E402

SIRAJ_PAIR_SOURCE = Path(os.environ.get("PROJECT_ROOT", ".") + "/siraj_pair_level_table.hg38.tsv")
HAPLOTYPE_NAME_TO_CODE = {"REF": "00", "A": "10", "B": "01", "AB": "11"}


def load_pair_ground_truth(dataset: str) -> pd.DataFrame:
    """One row per (pair, cell_type) with standardized chrom1/pos1/ref1/alt1/chrom2/pos2/ref2/alt2."""
    if dataset == "abell":
        df = pd.read_csv(CANONICAL_ROOT / "labels/abell_pair_labels.tsv.gz", sep="\t", low_memory=False)
    elif dataset == "siraj":
        df = pd.read_csv(SIRAJ_PAIR_SOURCE, sep="\t", low_memory=False)
    else:
        raise ValueError(f"no pair ground truth for dataset={dataset!r}")
    for c in ("chrom1", "chrom2"):
        df[c] = df[c].astype(str)
    for c in ("pos1", "pos2"):
        df[c] = df[c].astype(int)
    # Built from coordinates, not source_pair_id/source_pair_id-like columns: Abell's
    # source_pair_id is NOT a unique key (a "hub" variant paired with several different partners
    # can share one source_pair_id across genuinely different pairs -- verified: 2,038 rows but
    # only ~2,020 distinct source_pair_id; coordinate pairs are unique in every case, 2,038/2,038).
    coord_id = df["chrom1"] + ":" + df["pos1"].astype(str) + "_" + df["chrom2"] + ":" + df["pos2"].astype(str)
    if dataset == "siraj":
        # Siraj's table is (pair, cell_type) row-level (9,988 rows = 2,504 unique coordinate pairs
        # x up to 5 cell types each; verified (coord, cell_type) is 9,988/9,988 unique, coord alone
        # is not). pair_metadata's schema has no separate cell_type column, so cell_type must be
        # folded into pair_id itself -- the pair analogue of why single-variant metadata needs
        # (variant_id, cell_type).
        df["pair_id"] = coord_id + "_" + df["cell_type"].astype(str)
    else:
        df["pair_id"] = coord_id
    if df["pair_id"].duplicated().any():
        raise ValueError(f"{dataset}: pair_id is not unique -- investigate before proceeding")
    return df


def filter_snv_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Restrict to pairs where BOTH members are canonical single-base ACGT SNVs -- the same
    qc_pass definition used for single variants throughout this package (PROBING_PROTOCOL.yaml
    sec 2: "canonical single-base ACGT SNV with ref != alt"). Indel-containing pairs (e.g. Abell's
    var277, G>GA) are mechanically extractable via build_pair()'s indel-cropping path, but that
    introduces frame-shift/pooling-span interpretation this package has never validated for singles
    either, so they are excluded here rather than silently handled differently from the rest of the
    benchmark. Verified: this keeps 19/19 Abell official non-additive positives and 149/178
    (84%) of Siraj's significant pairs (mpra_epsilon non-null)."""
    def is_snv(ref, alt):
        return ref.astype(str).str.len().eq(1) & alt.astype(str).str.len().eq(1) & (ref != alt)
    mask = (is_snv(pairs["ref1"], pairs["alt1"]) & is_snv(pairs["ref2"], pairs["alt2"])
            & pairs["ref1"].isin(list("ACGT")) & pairs["alt1"].isin(list("ACGT"))
            & pairs["ref2"].isin(list("ACGT")) & pairs["alt2"].isin(list("ACGT")))
    return pairs.loc[mask].reset_index(drop=True)


def attach_group_fold(pairs: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """group_id/fold from the frozen single-variant split manifest -- authoritative, never invented.
    Both pair members must already share one group/fold (protocol's own verified guarantee); this
    is re-checked here, not assumed."""
    splits = pd.read_csv(CANONICAL_ROOT / f"splits/{dataset}_probe_folds.tsv", sep="\t", low_memory=False)
    lut = splits.set_index("variant_id")[["locus_group", "fold"]]

    def lookup(vid: str, which: str) -> pd.Series:
        if vid not in lut.index:
            return pd.Series({f"group_id_{which}": None, f"fold_{which}": None})
        row = lut.loc[vid]
        return pd.Series({f"group_id_{which}": row["locus_group"], f"fold_{which}": row["fold"]})

    v1 = (pairs["chrom1"] + ":" + pairs["pos1"].astype(str) + ":" + pairs["ref1"] + ":" + pairs["alt1"])
    v2 = (pairs["chrom2"] + ":" + pairs["pos2"].astype(str) + ":" + pairs["ref2"] + ":" + pairs["alt2"])
    g1 = v1.apply(lambda v: lookup(v, "1"))
    g2 = v2.apply(lambda v: lookup(v, "2"))
    out = pd.concat([pairs.reset_index(drop=True), g1.reset_index(drop=True), g2.reset_index(drop=True)], axis=1)
    out["variant1_id"], out["variant2_id"] = v1.values, v2.values

    has_both = out["group_id_1"].notna() & out["group_id_2"].notna()
    mismatched = has_both & (out["group_id_1"] != out["group_id_2"])
    out["group_id"] = out["group_id_1"]
    out["fold"] = out["fold_1"]
    out["group_fold_available"] = has_both & ~mismatched
    return out


def pair_oligo_bin_span(left0_local: int, right0_local: int, bin_size: int,
                         crop_offset_bp: int = 0, upstream: int = 99, downstream: int = 100) -> dict:
    """Generalization of extraction_common.oligo_bin_span to a two-variant window: covers
    [leftmost_variant - upstream, rightmost_variant + downstream] instead of one center +- span.
    left0_local/right0_local are LOCAL (0-based, relative to the fetched sequence's own start),
    i.e. `edit['pos0'] - start0` for the leftmost/rightmost edit -- the same coordinate space
    oligo_bin_span's center_bp already uses (a constant equal to WINDOW_LEN//2 for singles)."""
    win_start = left0_local - upstream
    win_end = right0_local + downstream  # inclusive
    local_start = win_start - crop_offset_bp
    local_end = win_end - crop_offset_bp
    bin_lo = local_start // bin_size
    bin_hi = local_end // bin_size
    overlaps = []
    for b in range(bin_lo, bin_hi + 1):
        bin_start = b * bin_size
        bin_end = bin_start + bin_size
        ov_start = max(local_start, bin_start)
        ov_end = min(local_end + 1, bin_end)
        overlaps.append({"bin": int(b), "overlap_bp": int(max(0, ov_end - ov_start)),
                          "bin_bp": int(bin_size), "full": bool(ov_end - ov_start == bin_size)})
    return {"window_bp": [int(win_start), int(win_end)], "bin_lo": int(bin_lo), "bin_hi": int(bin_hi),
            "n_bins": int(bin_hi - bin_lo + 1), "bins": overlaps}


def build_haplotypes(fasta, row: pd.Series, length: int) -> dict[str, str] | None:
    """The 4 haplotype sequences {00,10,01,11} for one pair row, plus the local (leftmost,rightmost)
    variant offsets needed for pooling. Returns None (skip, do not crash) on any construction
    failure -- ref mismatch, insufficient context, overlapping alleles, cross-chromosome -- exactly
    mirroring how drop_variants_without_context() skips rather than aborts for singles."""
    try:
        window = build_pair(fasta, row, length)
    except ValueError:
        return None
    left0 = min(int(row["pos1"]) - 1, int(row["pos2"]) - 1)
    right0 = max(int(row["pos1"]) - 1, int(row["pos2"]) - 1)
    left0_local = left0 - window.start0
    right0_local = right0 - window.start0
    seqs = {HAPLOTYPE_NAME_TO_CODE[name]: hap.sequence for name, hap in window.haplotypes.items()}
    return {"sequences": seqs, "left0_local": left0_local, "right0_local": right0_local}


def write_pair_shared_format(model_name: str, dataset: str, pair_rows: pd.DataFrame,
                              z_by_haplotype: dict[str, np.ndarray]) -> pd.DataFrame:
    """Writes embeddings/<model>/<dataset>/pair_metadata.tsv.gz + pair_delta_z_0.npy-style arrays,
    one array per haplotype code, matching the README's pair_metadata schema exactly:
    [pair_id, group_id, fold, haplotype, embedding_file, embedding_row]."""
    out_dir = PKG_ROOT / "embeddings" / model_name / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_out = []
    for code, arr in z_by_haplotype.items():
        fname = f"pair_z_{code}.npy"
        np.save(out_dir / fname, arr.astype(np.float32))
        for i, (_, r) in enumerate(pair_rows.iterrows()):
            rows_out.append({"pair_id": r["pair_id"], "group_id": r["group_id"], "fold": r["fold"],
                              "haplotype": code, "embedding_file": fname, "embedding_row": i})
    meta = pd.DataFrame(rows_out)[["pair_id", "group_id", "fold", "haplotype", "embedding_file", "embedding_row"]]
    meta.to_csv(out_dir / "pair_metadata.tsv.gz", sep="\t", index=False, compression="gzip")
    return meta
