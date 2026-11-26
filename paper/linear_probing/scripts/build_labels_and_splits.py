#!/usr/bin/env python3
"""Build the canonical label tables (Part 1) and leakage-safe frozen splits (Part 2).

This is the script that defines the shared benchmark population. Everything downstream -- NT, Evo2,
and later AlphaGenome/Enformer/Borzoi -- consumes its output unchanged, so the design decisions it
implements are documented in the comments below and in PROBING_PROTOCOL.yaml.

Two properties matter more than anything else in this file:

C1  Label tables are MODEL-AGNOSTIC. Eligibility is technical QC only (hg38 ref match, canonical
    SNV, finite effect). We never intersect against which models happen to have predictions, because
    that would encode "which models happened to be run" into the shared population. The cross-model common
    set is built separately (paper/analysis/scripts/00_build_common_sets.py).

C2/C3  Variants joined by an assayed pair are forced into the SAME group. Without this, variant A
    and variant B of a test pair can land in different folds, and the probe trains on one member of
    the very pair it is later asked to predict epistasis for. Implemented by giving both members a
    shared ``pair:<id>`` token, so union-find merges them -- and merges any credible sets or eGenes
    that a pair transitively links.

Outputs
    labels/{siraj,abell,kircher}_single_labels.tsv.gz
    splits/{siraj,abell,kircher}_probe_folds.tsv
    qc/group_component_report.json
    qc/split_leakage_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

from group_folds import balanced_group_folds, component_ids  # noqa: E402
from io_utils import atomic_json, atomic_tsv, sha256_file  # noqa: E402
from path_safety import PROJECT_ROOT  # noqa: E402

HIST = Path(os.environ.get("PROBING_SOURCE_DATA", "."))
RESULTS = Path(os.environ.get("PROBING_RESULTS_DIR", "results"))

SEED = 20260908
N_FOLDS = 5

# A component holding more than this share of a dataset's variants stops being a usable test fold:
# holding it out removes a large slice of training data, and the remaining folds stop being
# comparable. Flagged loudly rather than quietly absorbed by the balancer.
COMPONENT_SHARE_WARN = 0.15

# Designed-oligo span per dataset, used for the overlap edge (C8). This is an assay design
# parameter, never tuned. Provenance for each value:
#   siraj   200 bp -- measured directly from allele1_oligo/allele2_oligo in stable2.txt.gz
#   abell   200 bp -- PROVISIONAL: Abell's designed oligo length is not documented in any local
#           table. 200 bp removes all 141 measured cross-fold overlapping neighbours. If Abell's
#           true oligo is longer this is a lower bound and some residual overlap may remain; if
#           shorter we have over-merged slightly, which costs a little power but leaks nothing.
#           Must be confirmed against the Abell assay design before results are final.
#   kircher None -- not needed. Grouping by regulatory element already yields zero cross-fold
#           neighbours within 500 bp, because every mutagenized position of an element is one group.
OLIGO_SPAN_BP = {"siraj": 200, "abell": 200, "kircher": None}

SCHEMA = [
    "dataset", "variant_id", "chrom", "pos", "ref", "alt", "cell_type",
    "experimental_effect", "experimental_se", "qc_pass", "group_id", "fold",
]


# --------------------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------------------

def canonical_snv(ref: object, alt: object) -> bool:
    return (
        isinstance(ref, str) and isinstance(alt, str)
        and len(ref) == len(alt) == 1
        and ref in "ACGT" and alt in "ACGT" and ref != alt
    )


def snv_mask(frame: pd.DataFrame, ref_col: str, alt_col: str) -> np.ndarray:
    return np.fromiter(
        (canonical_snv(r, a) for r, a in zip(frame[ref_col], frame[alt_col])),
        dtype=bool, count=len(frame),
    )


def variant_id(chrom: pd.Series, pos: pd.Series, ref: pd.Series, alt: pd.Series) -> pd.Series:
    """Canonical one-based hg38 key: chrom:pos:ref:alt."""
    return (chrom.astype(str) + ":" + pd.to_numeric(pos).astype("int64").astype(str)
            + ":" + ref.astype(str) + ":" + alt.astype(str))


def drop_uncoordinated(rows: pd.DataFrame, dataset: str) -> tuple[pd.DataFrame, dict]:
    """Remove rows with no hg38 coordinates, recording exactly how many and why.

    A row without coordinates has no ``variant_id``, cannot be embedded by any model, and carries no
    measurable effect -- so it is outside every model's population by construction, not by a choice
    this protocol makes. Dropping it is a precondition for having an identifier at all. The count and
    the source's own exclusion reasons are reported so this is auditable rather than silent.
    """
    missing = (rows.hg38_chrom.isna() | rows.hg38_pos.isna()
               | rows.hg38_ref.isna() | rows.hg38_alt.isna())
    reasons = {}
    if "exclusion_reason" in rows.columns:
        reasons = {str(k): int(v) for k, v in
                   rows.loc[missing, "exclusion_reason"].value_counts(dropna=False).items()}
    report = {
        "rows_dropped_missing_hg38_coordinates": int(missing.sum()),
        "dropped_source_exclusion_reasons": reasons,
        "dropped_rows_with_a_finite_effect": 0,
    }
    if missing.any():
        for col in ("log2_value", "log2Skew", "log2FoldChange_allele"):
            if col in rows.columns:
                report["dropped_rows_with_a_finite_effect"] = int(
                    pd.to_numeric(rows.loc[missing, col], errors="coerce").notna().sum())
                break
        if report["dropped_rows_with_a_finite_effect"]:
            raise RuntimeError(
                f"{dataset}: {report['dropped_rows_with_a_finite_effect']} rows lack hg38 "
                "coordinates but carry a finite effect -- investigate before dropping")
    return rows.loc[~missing].reset_index(drop=True), report


def oligo_overlap_tokens(labels: pd.DataFrame, span: int, dataset: str) -> tuple[dict, dict]:
    """Edge between variants whose designed oligos overlap (C8).

    Why this is needed. Annotation-based grouping alone leaves most Siraj variants as singleton
    components, because the source ``region`` field covers only 25.8% of variants. Measured
    consequence before this fix: 26,119 pairs of QC-passing Siraj variants sat within 200 bp of each
    other -- i.e. their 200 bp designed oligos physically overlap -- while being assigned to
    *different* folds. That is direct train/test leakage of shared assayed sequence, and no
    annotation coverage improvement fixes it.

    Why this is not the "arbitrary fixed genomic window" that Part 2 forbids. A 150 bp bin is a
    heuristic imposed on the genome. This edge is derived from the actual construct the experiment
    measured: two variants are linked exactly when the oligo carrying one contains part of the
    sequence carrying the other. The span is the assay's designed oligo length, not a tuned
    parameter, and the resulting groups make train and test *sequence-disjoint*, which is the
    property the split is supposed to guarantee.

    Chaining was measured, not assumed: transitive merging via overlap grows Siraj's largest
    component only from 707 variants (0.23%) to 853 (0.28%), far below the 15% flag threshold.
    """
    edges: dict[str, set[str]] = defaultdict(set)
    n_edges = 0
    frame = labels.drop_duplicates("variant_id")[["variant_id", "chrom", "pos"]]
    for _, group in frame.groupby("chrom", sort=False):
        group = group.sort_values("pos")
        ids = group.variant_id.to_numpy()
        pos = group.pos.to_numpy()
        for i in range(len(pos) - 1):
            j = i + 1
            # link every downstream neighbour whose oligo still overlaps, not just the next one
            while j < len(pos) and pos[j] - pos[i] < span:
                token = f"ovl:{hashlib.sha256('||'.join(sorted((ids[i], ids[j]))).encode()).hexdigest()[:16]}"
                edges[ids[i]].add(token)
                edges[ids[j]].add(token)
                n_edges += 1
                j += 1
    meta = {
        "oligo_span_bp": span,
        "rule": "link variants whose designed oligos share sequence (|pos_i - pos_j| < span)",
        "overlap_edges": n_edges,
        "variants_with_an_overlap_edge": len(edges),
    }
    return edges, meta


def pair_member_ids(pairs: pd.DataFrame, i: int) -> pd.Series:
    return variant_id(pairs[f"chrom{i}"], pairs[f"pos{i}"], pairs[f"ref{i}"], pairs[f"alt{i}"])


def stable_pair_id(dataset: str, a: str, b: str) -> str:
    """Order-independent pair identifier, so A|B and B|A never create two edges."""
    canonical = "||".join(sorted((a, b)))
    return f"{dataset}_pair_{hashlib.sha256(canonical.encode()).hexdigest()[:20]}"


def load_pair_edges(dataset: str, path: Path) -> tuple[dict[str, set[str]], dict]:
    """Return variant_id -> {pair tokens}, giving both members of a pair a shared token (C2/C3)."""
    pairs = pd.read_csv(path, sep="\t", low_memory=False)
    a, b = pair_member_ids(pairs, 1), pair_member_ids(pairs, 2)
    tokens: dict[str, set[str]] = defaultdict(set)
    n_edges = 0
    for va, vb in zip(a, b):
        if not isinstance(va, str) or not isinstance(vb, str) or va == vb:
            continue
        token = f"pair:{stable_pair_id(dataset, va, vb)}"
        tokens[va].add(token)
        tokens[vb].add(token)
        n_edges += 1
    degree = pd.Series({v: len(t) for v, t in tokens.items()}, dtype="int64")
    meta = {
        "pair_table": str(path),
        "pair_rows": int(len(pairs)),
        "unique_pair_edges": int(len({t for s in tokens.values() for t in s})),
        "edge_instances": int(n_edges),
        "variants_touched_by_a_pair": int(len(tokens)),
        # hub detection: a variant in many pairs is what makes union-find snowball
        "max_pairs_per_variant": int(degree.max()) if len(degree) else 0,
        "variants_in_2plus_pairs": int((degree >= 2).sum()) if len(degree) else 0,
    }
    return tokens, meta


# --------------------------------------------------------------------------------------
# dataset builders -- each returns (labels, token_records, provenance)
# --------------------------------------------------------------------------------------

def build_abell() -> tuple[pd.DataFrame, list, dict]:
    """Abell: signed allelic MPRA effect in GM12878. Group unit = eGene/eQTL locus."""
    source = HIST / "data/abell_single_variant_table.hg38.full.long.tsv.gz"
    rows = pd.read_csv(source, sep="\t", low_memory=False)
    rows, coord_report = drop_uncoordinated(rows, "abell")

    effect = pd.to_numeric(rows.log2FoldChange_allele, errors="coerce")
    # qc_pass is a COLUMN, not a pre-applied filter: downstream consumers can see the full
    # population and verify no silent subsetting happened.
    qc = (rows.hg38_ref_check.eq("match")
          & effect.notna()
          & snv_mask(rows, "hg38_ref", "hg38_alt"))

    vid = variant_id(rows.hg38_chrom, rows.hg38_pos, rows.hg38_ref, rows.hg38_alt)
    labels = pd.DataFrame({
        "dataset": "abell",
        "variant_id": vid,
        "chrom": rows.hg38_chrom.astype(str),
        "pos": pd.to_numeric(rows.hg38_pos).astype("int64"),
        "ref": rows.hg38_ref.astype(str),
        "alt": rows.hg38_alt.astype(str),
        "cell_type": "GM12878",
        # sign convention ALT-minus-REF, verified empirically against the independent pair table
        # (scripts/verify_abell_sign_convention.py): Spearman +0.530 / +0.521. No sign flip.
        "experimental_effect": effect,
        "experimental_se": pd.to_numeric(rows.lfcSE_allele, errors="coerce"),
        "qc_pass": qc,
        "padj_allele": pd.to_numeric(rows.padj_allele, errors="coerce"),
        "pvalue_allele": pd.to_numeric(rows.pvalue_allele, errors="coerce"),
        "baseMean_allele": pd.to_numeric(rows.baseMean_allele, errors="coerce"),
        "geneID": rows.geneID,
        "varID": rows.varID,
        "pool": rows.pool,
    })

    pair_tokens, pair_meta = load_pair_edges("abell", HIST / "data/abell_pair_level_table.hg38.tsv")

    overlap_tokens, overlap_meta = oligo_overlap_tokens(labels, OLIGO_SPAN_BP["abell"], "abell")

    records = []
    for key, group in labels.groupby("variant_id", sort=False):
        tokens = [f"variant:{key}"]
        tokens += sorted(overlap_tokens.get(key, ()))
        tokens += [f"gene:{x}" for x in group.geneID.dropna().astype(str).unique() if x.startswith("ENSG")]
        tokens += [f"construct:{x}" for x in group.varID.dropna().astype(str).unique()]
        tokens += sorted(pair_tokens.get(key, ()))
        records.append((str(key), tokens))
    # pair members with no single-variant row still join the graph, so their group/fold exists
    for key, tokens in pair_tokens.items():
        if key not in set(labels.variant_id):
            records.append((str(key), [f"variant:{key}", *sorted(tokens)]))

    provenance = {
        "source": str(source), "source_sha256": sha256_file(source),
        "coordinate_availability": coord_report,
        "rows": int(len(labels)), "unique_variants": int(labels.variant_id.nunique()),
        "qc_pass_rows": int(qc.sum()), "qc_pass_variants": int(labels.loc[qc].variant_id.nunique()),
        "effect_column": "log2FoldChange_allele", "se_column": "lfcSE_allele",
        "sign_convention": "ALT-minus-REF (verified empirically; see logs/abell_sign_convention_verification.txt)",
        "group_tokens": ["variant", "gene(ENSG)", "construct(varID)", "pair(C3)", "overlap(C8)"],
        "pair_edges": pair_meta,
        "oligo_overlap": overlap_meta,
    }
    return labels, records, provenance


def siraj_region_oligo_tokens(hg19_keys: set[str]) -> tuple[dict, dict, dict]:
    """Source region ids and designed-oligo sequence hashes, both keyed by hg19 variant."""
    regions: dict[str, set[str]] = defaultdict(set)
    core = HIST / "outputs/siraj_nt/source/zenodo_preprocess/data/preprocess/core_mpra.txt.gz"
    for chunk in pd.read_csv(core, sep="\t", usecols=["variant", "region"], chunksize=200_000, low_memory=False):
        chunk = chunk.loc[chunk.variant.astype(str).isin(hg19_keys) & chunk.region.notna()]
        for v, r in chunk.drop_duplicates().itertuples(index=False):
            regions[str(v)].add(str(r))

    oligos: dict[str, set[str]] = defaultdict(set)
    stable2 = HIST / "outputs/siraj_nt/source/zenodo_tables/tables/stable2.txt.gz"
    for chunk in pd.read_csv(stable2, sep="\t", chunksize=100_000, low_memory=False):
        chunk = chunk.loc[chunk.variant.astype(str).isin(hg19_keys)]
        for v, a1, a2 in chunk[["variant", "allele1_oligo", "allele2_oligo"]].itertuples(index=False):
            for seq in (a1, a2):
                if isinstance(seq, str) and seq:
                    oligos[str(v)].add(hashlib.sha256(seq.upper().encode()).hexdigest())

    meta = {"core_mpra": str(core), "stable2": str(stable2),
            "variants_with_region": len(regions), "variants_with_oligo": len(oligos)}
    return regions, oligos, meta


def build_siraj() -> tuple[pd.DataFrame, list, dict]:
    """Siraj: signed log2Skew across 5 cell types. Group unit = fine-mapping / local locus."""
    source = HIST / "data/siraj_single_variant_table.hg38.full.long.tsv.gz"
    rows = pd.read_csv(source, sep="\t", low_memory=False)
    rows, coord_report = drop_uncoordinated(rows, "siraj")

    effect = pd.to_numeric(rows.log2Skew, errors="coerce")
    qc = (rows.hg38_ref_check.eq("match")
          & effect.notna()
          & snv_mask(rows, "hg38_ref", "hg38_alt"))

    vid = variant_id(rows.hg38_chrom, rows.hg38_pos, rows.hg38_ref, rows.hg38_alt)
    cell = rows.cell_type.replace({"HEPG2": "HepG2", "SKNSH": "SK-N-SH"})
    labels = pd.DataFrame({
        "dataset": "siraj",
        "variant_id": vid,
        "chrom": rows.hg38_chrom.astype(str),
        "pos": pd.to_numeric(rows.hg38_pos).astype("int64"),
        "ref": rows.hg38_ref.astype(str),
        "alt": rows.hg38_alt.astype(str),
        "cell_type": cell,
        # log2Skew is ALT-oligo minus REF-oligo (Siraj et al.); positive = ALT more active.
        # Matches delta_z = z_alt - z_ref directly. No sign transformation.
        "experimental_effect": effect,
        "experimental_se": pd.to_numeric(rows.log2Skew_SE, errors="coerce"),
        "qc_pass": qc,
        "log2Skew_FDR": pd.to_numeric(rows.log2Skew_FDR, errors="coerce"),
        "active": rows.active,
        "emVar": rows.emVar,
        "active_any_cell_type": rows["Active (any cell-type)"],
        "emVar_any_cell_type": rows["emVar (any cell-type)"],
        "log2FC_activity": pd.to_numeric(rows.log2FC_activity, errors="coerce"),
        "variant_hg19": rows.variant_hg19,
    })

    hg19 = set(rows.variant_hg19.dropna().astype(str))
    regions, oligos, region_meta = siraj_region_oligo_tokens(hg19)

    pair_path = HIST / "pair_level_prediction/input_files/siraj_pair_level_table.with_official_haplos_ints.tsv"
    pair_tokens, pair_meta = load_pair_edges("siraj", pair_path)

    # credible-set tokens come from the pair table (the single-variant table carries no cs_id).
    # Union-find then merges credible sets that an assayed pair links, exactly as Part 2 requires.
    pairs = pd.read_csv(pair_path, sep="\t", low_memory=False)
    cs_tokens: dict[str, set[str]] = defaultdict(set)
    for i in (1, 2):
        ids = pair_member_ids(pairs, i)
        for v, cs in zip(ids, pairs[f"cs_id{i}"]):
            if isinstance(cs, str) and cs and cs.lower() not in {"nan", "na", "none"}:
                cs_tokens[v].add(f"cs:{cs}")

    overlap_tokens, overlap_meta = oligo_overlap_tokens(labels, OLIGO_SPAN_BP["siraj"], "siraj")

    known = set(labels.variant_id)
    records = []
    for key, group in labels.groupby("variant_id", sort=False):
        tokens = [f"variant:{key}"]
        tokens += sorted(overlap_tokens.get(key, ()))
        for old in group.variant_hg19.dropna().astype(str).unique():
            tokens += [f"region:{x}" for x in regions.get(old, ())]
            tokens += [f"oligo:{x}" for x in oligos.get(old, ())]
        tokens += sorted(cs_tokens.get(key, ()))
        tokens += sorted(pair_tokens.get(key, ()))
        records.append((str(key), tokens))
    for key in set(pair_tokens) | set(cs_tokens):
        if key not in known:
            records.append((str(key), [f"variant:{key}",
                                       *sorted(cs_tokens.get(key, ())),
                                       *sorted(pair_tokens.get(key, ()))]))

    labels = labels.drop(columns="variant_hg19")
    provenance = {
        "source": str(source), "source_sha256": sha256_file(source),
        "coordinate_availability": coord_report,
        "rows": int(len(labels)), "unique_variants": int(labels.variant_id.nunique()),
        "qc_pass_rows": int(qc.sum()), "qc_pass_variants": int(labels.loc[qc].variant_id.nunique()),
        "cell_types": sorted(cell.dropna().unique().tolist()),
        "effect_column": "log2Skew", "se_column": "log2Skew_SE",
        "sign_convention": "ALT-minus-REF (Siraj et al.; positive = ALT more active). No flip.",
        "primary_population_unfiltered_by": ["log2Skew_FDR", "emVar", "active", "effect magnitude"],
        "group_tokens": ["variant", "region", "oligo(sha256)", "cs_id(C2)", "pair(C2)", "overlap(C8)"],
        "region_oligo": region_meta, "pair_edges": pair_meta,
        "oligo_overlap": overlap_meta,
        "variants_with_credible_set": len(cs_tokens),
    }
    return labels, records, provenance


def build_kircher() -> tuple[pd.DataFrame, list, dict]:
    """Kircher: saturation mutagenesis log2 effect. Group unit = regulatory element."""
    source = HIST / "kircher_saturation_mutagenesis/data/kircher_all_rows_hg38.tsv.gz"
    rows = pd.read_csv(source, sep="\t", low_memory=False)
    rows, coord_report = drop_uncoordinated(rows, "kircher")

    effect = pd.to_numeric(rows.log2_value, errors="coerce")
    qc = (rows.hg38_ref_check.eq("match")
          & effect.notna()
          & rows.eligible_for_scoring.astype(str).str.lower().eq("true")
          & snv_mask(rows, "hg38_ref", "hg38_alt"))

    vid = variant_id(rows.hg38_chrom, rows.hg38_pos, rows.hg38_ref, rows.hg38_alt)
    labels = pd.DataFrame({
        "dataset": "kircher",
        "variant_id": vid,
        "chrom": rows.hg38_chrom.astype(str),
        "pos": pd.to_numeric(rows.hg38_pos).astype("int64"),
        "ref": rows.hg38_ref.astype(str),
        "alt": rows.hg38_alt.astype(str),
        "cell_type": rows.assay_cell_line.fillna("unspecified"),
        "experimental_effect": effect,
        # Kircher's source table carries no standard error. Left NA rather than fabricated.
        "experimental_se": np.nan,
        "qc_pass": qc,
        "p_value": pd.to_numeric(rows.p_value, errors="coerce"),
        "element_file_stem": rows.element_file_stem,
        "element": rows.element,
        "element_type": rows.element_type,
        "target_gene": rows.target_gene,
        "exclusion_reason": rows.exclusion_reason,
    })

    records = []
    for key, group in labels.groupby("variant_id", sort=False):
        tokens = [f"variant:{key}"]
        tokens += [f"element:{x}" for x in group.element_file_stem.dropna().astype(str).unique()]
        records.append((str(key), tokens))

    provenance = {
        "source": str(source), "source_sha256": sha256_file(source),
        "coordinate_availability": coord_report,
        "rows": int(len(labels)), "unique_variants": int(labels.variant_id.nunique()),
        "qc_pass_rows": int(qc.sum()), "qc_pass_variants": int(labels.loc[qc].variant_id.nunique()),
        "effect_column": "log2_value", "se_column": None,
        "se_note": "source provides no SE; experimental_se is NA by design, not imputed",
        "group_tokens": ["variant", "element(element_file_stem)"],
        "oligo_overlap": {
            "oligo_span_bp": None,
            "rule": "not applied -- element grouping already yields zero cross-fold neighbours "
                    "within 500 bp, since all mutagenized positions of an element form one group",
            "overlap_edges": 0, "variants_with_an_overlap_edge": 0,
        },
        "pair_edges": None,
        "pair_transfer": "not applicable -- Kircher has no diplotype data",
    }
    return labels, records, provenance


# --------------------------------------------------------------------------------------
# grouping, folding, QC
# --------------------------------------------------------------------------------------

def component_report(dataset: str, groups: dict[str, str], labels: pd.DataFrame) -> dict:
    """Component-size distribution. A runaway component silently destroys a test fold."""
    sizes = pd.Series(groups).value_counts()
    n_variants = int(len(groups))
    largest = int(sizes.iloc[0])
    share = largest / n_variants if n_variants else 0.0
    top = [{"group_id": g, "variants": int(n), "share": round(n / n_variants, 6)}
           for g, n in sizes.head(10).items()]
    return {
        "dataset": dataset,
        "n_variants": n_variants,
        "n_components": int(len(sizes)),
        "largest_component_variants": largest,
        "largest_component_share": round(share, 6),
        "exceeds_warn_threshold": bool(share > COMPONENT_SHARE_WARN),
        "warn_threshold": COMPONENT_SHARE_WARN,
        "singleton_components": int((sizes == 1).sum()),
        "size_quantiles": {q: float(sizes.quantile(q)) for q in (0.5, 0.9, 0.99, 1.0)},
        "top10_components": top,
    }


def assign_folds(labels: pd.DataFrame, groups: dict[str, str], dataset: str) -> dict[str, int]:
    """Fold per group, balanced on QC-passing observation count (the data actually used)."""
    weights: dict[str, int] = defaultdict(int)
    for g in set(groups.values()):
        weights[g] = 0
    usable = labels.loc[labels.qc_pass]
    for g, n in usable.variant_id.map(groups).value_counts().items():
        weights[str(g)] = int(n)
    return balanced_group_folds(pd.Series(weights, dtype="int64"), N_FOLDS, SEED)


def pair_fold_assertion(dataset: str, pair_path: Path, groups: dict, folds: dict) -> dict:
    """Direct proof C2/C3 worked: both members of every assayed pair share one group and one fold."""
    pairs = pd.read_csv(pair_path, sep="\t", low_memory=False)
    a, b = pair_member_ids(pairs, 1), pair_member_ids(pairs, 2)
    seen, split_group, split_fold, unmapped = set(), 0, 0, 0
    for va, vb in zip(a, b):
        if va == vb:
            continue
        key = tuple(sorted((va, vb)))
        if key in seen:
            continue
        seen.add(key)
        ga, gb = groups.get(va), groups.get(vb)
        if ga is None or gb is None:
            unmapped += 1
            continue
        if ga != gb:
            split_group += 1
        if folds.get(ga) != folds.get(gb):
            split_fold += 1
    return {
        "dataset": dataset,
        "unique_pairs_checked": len(seen),
        "pairs_with_members_in_different_groups": split_group,
        "pairs_with_members_in_different_folds": split_fold,
        "pairs_with_unmapped_member": unmapped,
        "passed": split_group == 0 and split_fold == 0 and unmapped == 0,
    }


def leakage_checks(dataset: str, labels: pd.DataFrame) -> dict:
    per_variant_folds = labels.groupby("variant_id").fold.nunique()
    per_group_folds = labels.groupby("group_id").fold.nunique()
    per_variant_groups = labels.groupby("variant_id").group_id.nunique()
    usable = labels.loc[labels.qc_pass]
    checks = {
        "variant_in_exactly_one_fold": bool(per_variant_folds.max() == 1),
        "group_in_exactly_one_fold": bool(per_group_folds.max() == 1),
        "variant_in_exactly_one_group": bool(per_variant_groups.max() == 1),
        "all_folds_populated": bool(set(usable.fold.unique()) == set(range(N_FOLDS))),
        "no_null_folds": bool(labels.fold.notna().all()),
        "no_null_groups": bool(labels.group_id.notna().all()),
    }
    if dataset == "siraj":
        # every cell-type measurement of a variant must inherit one fold
        checks["variant_same_fold_across_cell_types"] = bool(
            labels.groupby(["variant_id", "cell_type"]).fold.nunique().max() == 1
            and per_variant_folds.max() == 1
        )
    fold_sizes = usable.groupby("fold").agg(
        rows=("variant_id", "size"), variants=("variant_id", "nunique"), groups=("group_id", "nunique")
    ).reset_index().to_dict("records")
    return {"dataset": dataset, "checks": checks,
            "status": "PASS" if all(checks.values()) else "FAIL",
            "fold_sizes_qc_pass": fold_sizes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default=str(PROJECT_ROOT))
    parser.add_argument("--datasets", nargs="*", default=["siraj", "abell", "kircher"])
    args = parser.parse_args()
    root = Path(args.output_root).resolve()

    builders = {"siraj": build_siraj, "abell": build_abell, "kircher": build_kircher}
    pair_paths = {
        "siraj": HIST / "pair_level_prediction/input_files/siraj_pair_level_table.with_official_haplos_ints.tsv",
        "abell": HIST / "data/abell_pair_level_table.hg38.tsv",
    }

    components, leakage, pair_assertions, provenances = [], [], [], {}

    for dataset in args.datasets:
        print(f"[{dataset}] building labels ...", flush=True)
        labels, records, provenance = builders[dataset]()

        print(f"[{dataset}] union-find over {len(records)} variants ...", flush=True)
        groups = component_ids(records, dataset)
        comp = component_report(dataset, groups, labels)
        components.append(comp)
        flag = "  *** EXCEEDS THRESHOLD ***" if comp["exceeds_warn_threshold"] else ""
        print(f"[{dataset}] {comp['n_components']} components; largest "
              f"{comp['largest_component_variants']} variants "
              f"({comp['largest_component_share']:.2%}){flag}", flush=True)

        folds = assign_folds(labels, groups, dataset)
        labels["group_id"] = labels.variant_id.map(groups)
        labels["fold"] = labels.group_id.map(folds).astype("int64")

        extra = [c for c in labels.columns if c not in SCHEMA]
        labels = labels[SCHEMA + extra]

        leak = leakage_checks(dataset, labels)
        leakage.append(leak)
        print(f"[{dataset}] leakage {leak['status']}", flush=True)

        if dataset in pair_paths:
            pa = pair_fold_assertion(dataset, pair_paths[dataset], groups, folds)
            pair_assertions.append(pa)
            print(f"[{dataset}] pair-partner assertion "
                  f"{'PASS' if pa['passed'] else 'FAIL'}: "
                  f"{pa['pairs_with_members_in_different_folds']} of "
                  f"{pa['unique_pairs_checked']} pairs split across folds", flush=True)

        # splits cover every variant in the graph, including pair members with no single-variant row
        split = pd.DataFrame({"variant_id": sorted(groups)})
        split["locus_group"] = split.variant_id.map(groups)
        split["fold"] = split.locus_group.map(folds).astype("int64")
        split["has_single_variant_label"] = split.variant_id.isin(set(labels.variant_id))

        atomic_tsv(labels, root / f"labels/{dataset}_single_labels.tsv.gz")
        atomic_tsv(split, root / f"splits/{dataset}_probe_folds.tsv")
        provenance["labels_file"] = str(root / f"labels/{dataset}_single_labels.tsv.gz")
        provenance["splits_file"] = str(root / f"splits/{dataset}_probe_folds.tsv")
        provenances[dataset] = provenance

    all_pass = (all(x["status"] == "PASS" for x in leakage)
                and all(x["passed"] for x in pair_assertions))
    any_warn = any(c["exceeds_warn_threshold"] for c in components)

    atomic_json({"seed": SEED, "n_folds": N_FOLDS, "datasets": provenances,
                 "component_reports": components}, root / "qc/group_component_report.json")
    atomic_json({"status": "PASS" if all_pass else "FAIL",
                 "component_warning": any_warn,
                 "leakage": leakage, "pair_partner_assertions": pair_assertions},
                root / "qc/split_leakage_report.json")

    print(json.dumps({"leakage_and_pair_assertions": "PASS" if all_pass else "FAIL",
                      "component_size_warning": any_warn}, indent=2))
    if not all_pass:
        raise SystemExit("LEAKAGE OR PAIR-PARTNER ASSERTION FAILED -- splits not fit to freeze")


if __name__ == "__main__":
    main()
