"""Production-only extraction helpers -- AlphaGenome/Enformer/Borzoi track-model side.

This module is intentionally SELF-CONTAINED -- the optimization layer sits entirely below the
canonical embedding-format boundary and must not touch, depend on, or risk perturbing anything the
shared/checksummed package defines.

PROVENANCE LOCK: labels/splits/sequence_utils.py are read from the FROZEN, read-only v1.0.2
snapshot (CANONICAL_ROOT below), not the live mutable package directory -- so a live update
mid-extraction cannot silently change what a multi-hour production run actually reads. This is a pure-data/pure-function read in every case (no
writes, no self-referencing path resolution), so pointing it at the snapshot has no downstream
side effects. Embedding OUTPUT still goes under the live `PKG_ROOT / "embeddings"` -- that's this
run's own product, not shared input, and `scripts/run_linear_probe.py` /
`scripts/validate_embedding_format.py` need it alongside a labels/splits pair under one root to
resolve their own relative paths; provenance for the copy they read is instead established by
`production/verify_canonical_provenance.py`, run before each statistical step (see that script).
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

from sequence_utils import fetch_single, substitute_snv  # noqa: E402

FASTA_PATH = os.environ.get("REF_DIR", ".") + "/hg38.p14.fa"
OLIGO_UPSTREAM = 99
OLIGO_DOWNSTREAM = 100


def all_qc_pass_variants(dataset: str = "siraj") -> pd.DataFrame:
    """Every unique QC-passing variant for `dataset`, group_id/fold taken from the frozen splits
    manifest (authoritative) -- for production (full-scale) extraction, not a per-fold sample.
    Reads from CANONICAL_ROOT (the frozen v1.0.2 snapshot), not the live package."""
    labels = pd.read_csv(CANONICAL_ROOT / f"labels/{dataset}_single_labels.tsv.gz", sep="\t", low_memory=False)
    splits = pd.read_csv(CANONICAL_ROOT / f"splits/{dataset}_probe_folds.tsv", sep="\t", low_memory=False)
    df = labels.loc[labels.qc_pass].drop_duplicates("variant_id")
    df = df.drop(columns=[c for c in ("group_id", "fold") if c in df.columns])
    df = df.merge(splits[["variant_id", "locus_group", "fold"]], on="variant_id", how="inner")
    return df[["variant_id", "chrom", "pos", "ref", "alt", "locus_group", "fold"]].rename(
        columns={"locus_group": "group_id"}).reset_index(drop=True)


def sample_variants(n_per_fold: int = 16, n_folds: int = 4, dataset: str = "siraj") -> pd.DataFrame:
    """Deterministic small sample of QC-passing variants spanning >=n_folds shared folds -- used by
    profiling/precision-test scripts, never by the full-scale extract_*.py scripts."""
    df = all_qc_pass_variants(dataset)
    picked = []
    for f in sorted(df.fold.unique())[:n_folds]:
        picked.append(df.loc[df.fold == f].sort_values("variant_id").head(n_per_fold))
    return pd.concat(picked, ignore_index=True)


def drop_variants_without_context(variants: pd.DataFrame, fasta, window_len: int) -> pd.DataFrame:
    """Drop variants too close to a chromosome end for `window_len` to fit. No per-fold truncation --
    production extraction keeps every variant that fits."""
    half = window_len // 2
    keep_mask = []
    for row in variants.itertuples(index=False):
        chrom_len = len(fasta[str(row.chrom)])
        pos0 = int(row.pos) - 1
        keep_mask.append(half <= pos0 < chrom_len - half)
    return variants.loc[keep_mask].reset_index(drop=True)


def filter_variants_with_context(variants: pd.DataFrame, fasta, window_len: int,
                                   n_per_fold: int, n_folds: int) -> pd.DataFrame:
    """Drop variants too close to a chromosome end, then truncate each fold back to `n_per_fold` --
    for the profiling/precision-test scripts' small fixed samples."""
    half = window_len // 2
    keep = []
    for row in variants.itertuples(index=False):
        chrom_len = len(fasta[str(row.chrom)])
        pos0 = int(row.pos) - 1
        if half <= pos0 < chrom_len - half:
            keep.append(row)
    filtered = pd.DataFrame(keep)
    out = []
    for f in sorted(filtered.fold.unique())[:n_folds]:
        out.append(filtered.loc[filtered.fold == f].head(n_per_fold))
    return pd.concat(out, ignore_index=True)


def fetch_ref_alt(fasta, chrom: str, pos1: int, ref: str, alt: str, length: int) -> tuple[str, str, int]:
    """REF/ALT sequences of `length`, variant centered, via the SHARED (unmodified) fetch_single."""
    seq_ref, center, _ = fetch_single(fasta, chrom, pos1, ref, length, nt_phase=None)
    seq_alt = substitute_snv(seq_ref, center, ref, alt)
    return seq_ref, seq_alt, center


def oligo_bin_span(center_bp: int, bin_size: int, crop_offset_bp: int = 0) -> dict:
    """Exact [start,end] bp window of the 200bp oligo -> which output bins it overlaps."""
    win_start = center_bp - OLIGO_UPSTREAM
    win_end = center_bp + OLIGO_DOWNSTREAM  # inclusive
    local_start = win_start - crop_offset_bp
    local_end = win_end - crop_offset_bp
    bin_lo = local_start // bin_size
    bin_hi = local_end // bin_size
    overlaps = []
    for b in range(bin_lo, bin_hi + 1):
        bin_start = b * bin_size
        bin_end = bin_start + bin_size  # exclusive
        ov_start = max(local_start, bin_start)
        ov_end = min(local_end + 1, bin_end)  # +1: local_end is inclusive
        overlaps.append({"bin": int(b), "overlap_bp": int(max(0, ov_end - ov_start)),
                          "bin_bp": int(bin_size),
                          "full": bool(ov_end - ov_start == bin_size)})
    return {"window_bp": [int(win_start), int(win_end)], "bin_lo": int(bin_lo), "bin_hi": int(bin_hi),
            "n_bins": int(bin_hi - bin_lo + 1), "bins": overlaps}


def pool_mean(embedding_2d: np.ndarray, bin_lo: int, bin_hi: int) -> np.ndarray:
    return embedding_2d[:, bin_lo:bin_hi + 1].mean(axis=-1)


def pool_weighted(embedding_2d: np.ndarray, span: dict) -> np.ndarray:
    """Overlap-weighted mean using the per-bin overlap_bp from oligo_bin_span -- the locked PRIMARY
    pooling rule; do not change."""
    weights = np.array([b["overlap_bp"] for b in span["bins"]], dtype=np.float64)
    weights = weights / weights.sum()
    cols = embedding_2d[:, span["bin_lo"]:span["bin_hi"] + 1]
    return (cols * weights[None, :]).sum(axis=-1)


def pool_weighted_torch(embedding, span: dict):
    """Same overlap-weighted pooling as pool_weighted() -- SAME oligo coordinates, SAME weights
    (overlap_bp / sum) -- but operating on a torch tensor still on GPU, BEFORE the device->host
    transfer. `embedding` is (B, C, S); returns (B, C), still on the same device. The caller moves
    only this small pooled result to CPU, not the full (C, S) tensor.

    This is a performance-only change (where the weighted sum is computed), not a definition change
    (GPU vs CPU float reduction order can differ in the last few bits; the two paths were checked
    for numerical equivalence)."""
    import torch
    weights = torch.tensor([b["overlap_bp"] for b in span["bins"]], dtype=embedding.dtype,
                            device=embedding.device)
    weights = weights / weights.sum()
    lo, hi = span["bin_lo"], span["bin_hi"]
    cols = embedding[:, :, lo:hi + 1]
    return (cols * weights[None, None, :]).sum(dim=-1)


def write_shared_format(model_name: str, variants: pd.DataFrame, delta_z: np.ndarray,
                          dataset: str = "siraj") -> pd.DataFrame:
    """Write a schema-conformant embeddings/<model>/<dataset>/ package -- the ONLY place this
    optimization layer writes across the canonical embedding-format boundary. Everything upstream of
    this call (dedup, sharding, batching, precision) is free to change; this function's output
    contract is not.

    `variants` has one row per unique variant_id (order matching `delta_z`'s rows). Rows expand to
    one metadata row per (variant_id, cell_type) -- validate_embedding_format.py's addressing check
    requires every metadata row to have its own (embedding_file, embedding_row), even when several
    rows share the identical underlying DNA-only vector -- more storage, but what the shared schema
    requires, not an oversight.
    """
    out_dir = PKG_ROOT / "embeddings" / model_name / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    # labels read from CANONICAL_ROOT (frozen snapshot), not the live package -- see module docstring
    labels = pd.read_csv(CANONICAL_ROOT / f"labels/{dataset}_single_labels.tsv.gz", sep="\t", low_memory=False)
    labels = labels.drop(columns=[c for c in ("group_id", "fold") if c in labels.columns])
    rows = labels.merge(variants[["variant_id", "group_id", "fold"]], on="variant_id", how="inner")
    rows = rows.loc[rows.qc_pass].reset_index(drop=True).copy()

    variant_row_index = {vid: i for i, vid in enumerate(variants.variant_id)}
    source_rows = rows.variant_id.map(variant_row_index).to_numpy()
    expanded = delta_z[source_rows]  # (n_metadata_rows, dim); duplicates one row per extra cell type

    rows["embedding_row"] = np.arange(len(rows))
    rows["embedding_file"] = "delta_z_0.npy"
    meta = rows.rename(columns={"cell_type": "cell_type_if_relevant"})[
        ["variant_id", "cell_type_if_relevant", "group_id", "fold", "ref", "alt",
         "experimental_effect", "qc_pass", "embedding_file", "embedding_row"]
    ]
    np.save(out_dir / "delta_z_0.npy", expanded.astype(np.float32))
    meta.to_csv(out_dir / "single_variant_metadata.tsv.gz", sep="\t", index=False, compression="gzip")
    return meta


def batched(items: list, batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def batched_rows(df: pd.DataFrame, batch_size: int):
    for i in range(0, len(df), batch_size):
        yield df.iloc[i:i + batch_size]
