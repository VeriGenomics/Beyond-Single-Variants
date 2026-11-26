#!/usr/bin/env python3
"""Batch-score single variants with local AlphaGenome PyTorch weights."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re

import pandas as pd
import pysam
import torch

from alphagenome_pytorch import AlphaGenome
from alphagenome_pytorch.config import DtypePolicy
from alphagenome_pytorch.variant_scoring.inference import VariantScoringModel
from alphagenome_pytorch.variant_scoring.scorers.center_mask import CenterMaskScorer
from alphagenome_pytorch.variant_scoring.types import (
    AggregationType,
    Interval,
    OutputType,
    Variant,
)

from variant_prediction_common import filter_tracks_by_cell_type, summarize_long_predictions


SUPPORTED_INTERVAL_WIDTHS = {
    "16kb": 2**14,
    "100kb": 2**17,
    "300kb": 2**18,
    "500kb": 2**19,
    "1mb": 2**20,
}

OUTPUT_CONFIGS = {
    "ATAC": (OutputType.ATAC, 501),
    "CAGE": (OutputType.CAGE, 501),
    "DNASE": (OutputType.DNASE, 501),
    "PROCAP": (OutputType.PROCAP, 501),
    "RNA_SEQ": (OutputType.RNA_SEQ, 501),
    "CHIP_HISTONE": (OutputType.CHIP_HISTONE, 2001),
    "CHIP_TF": (OutputType.CHIP_TF, 501),
}

PREDICTION_RECORD_KEYS = {
    "source_table",
    "cell_type",
    "variant_id",
    "chrom",
    "pos",
    "ref",
    "alt",
    "is_snv",
    "output_type",
    "scorer",
    "alphagenome_pt_effect",
    "interval_start",
    "interval_end",
    "interval_width",
    "track_index",
    "global_track_index",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest_tsv",
        default=os.environ.get("PROJECT_ROOT", ".") + "/prediction_inputs/variant_manifest.tsv",
    )
    ap.add_argument("--source_table", required=True)
    ap.add_argument("--cell_type", required=True)
    ap.add_argument("--shard_index", type=int, required=True)
    ap.add_argument("--num_shards", type=int, required=True)
    ap.add_argument(
        "--outdir",
        default=os.environ.get("PROJECT_ROOT", ".") + "/alphagenome_pt_predictions",
    )
    ap.add_argument(
        "--hg38_fa",
        default=os.environ.get("REF_DIR", ".") + "/hg38.p14.fa",
    )
    ap.add_argument(
        "--tracks_json",
        default=os.environ.get("EXTERNAL_DIR", ".") + "/chorus/chorus/oracles/alphagenome_source/alphagenome_tracks.json",
    )
    ap.add_argument("--weights", default=os.environ.get("ALPHAGENOME_PT_WEIGHTS"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--interval_width", default="100kb", choices=sorted(SUPPORTED_INTERVAL_WIDTHS))
    ap.add_argument("--dtype_policy", choices=["full", "mixed"], default="full")
    ap.add_argument("--organism", default="human")
    ap.add_argument("--target_mapping_tsv", default="")
    return ap.parse_args()


def load_shard_rows(args: argparse.Namespace) -> pd.DataFrame:
    df = pd.read_csv(args.manifest_tsv, sep="\t")
    df = df[(df["source_table"] == args.source_table) & (df["cell_type"] == args.cell_type)].copy()
    df = df.sort_values(["chrom", "pos", "ref", "alt"]).reset_index(drop=True)
    shard_size = (len(df) + args.num_shards - 1) // args.num_shards
    start = args.shard_index * shard_size
    end = min(len(df), (args.shard_index + 1) * shard_size)
    return df.iloc[start:end].copy()


def centered_interval(chrom: str, pos1: int, width: int, fa: pysam.FastaFile) -> Interval:
    chrom_len = fa.get_reference_length(chrom)
    start = (pos1 - 1) - (width // 2)
    end = start + width
    if start < 0:
        end -= start
        start = 0
    if end > chrom_len:
        start -= end - chrom_len
        end = chrom_len
    start = max(0, start)
    end = min(chrom_len, end)
    if end - start != width:
        raise ValueError(f"Could not place width={width} interval on {chrom}:{pos1}")
    return Interval(chromosome=chrom, start=start, end=end)


def combined_track_text(tracks: pd.DataFrame) -> pd.Series:
    text_cols = [
        c
        for c in ["output_type", "description", "identifier", "name", "cell_type", "chorus_type"]
        if c in tracks.columns
    ]
    return tracks[text_cols].fillna("").astype(str).agg(" | ".join, axis=1)


def filter_tracks_by_target_mapping(
    tracks: pd.DataFrame,
    source_table: str,
    target_mapping_tsv: str,
) -> pd.DataFrame:
    if not target_mapping_tsv:
        return pd.DataFrame()
    mapping_path = Path(target_mapping_tsv)
    if not mapping_path.exists():
        raise FileNotFoundError(f"target mapping not found: {mapping_path}")
    mapping = pd.read_csv(mapping_path, sep="\t")
    hit = mapping[mapping["element"].astype(str) == str(source_table)]
    if hit.empty:
        return pd.DataFrame()
    row = hit.iloc[0]
    tracks = tracks.copy()
    tracks["target_description"] = combined_track_text(tracks)

    output_to_pattern = {
        "DNASE": "dnase_pattern",
        "CHIP_HISTONE": "h3k_pattern",
        "CAGE": "cage_pattern",
        "RNA_SEQ": "rna_pattern",
    }
    masks = []
    for output_type_name, pattern_col in output_to_pattern.items():
        pattern = str(row.get(pattern_col, "")).strip()
        if not pattern or pattern.lower() == "nan":
            continue
        output_mask = tracks["output_type"].astype(str).eq(output_type_name)
        pattern_mask = tracks["target_description"].map(
            lambda value: re.search(pattern, str(value), flags=re.IGNORECASE) is not None
        )
        masks.append(output_mask & pattern_mask)
    if not masks:
        return pd.DataFrame()
    mask = masks[0].copy()
    for next_mask in masks[1:]:
        mask = mask | next_mask
    return tracks.loc[mask].copy()


def load_track_manifest(
    tracks_json: str,
    cell_type: str,
    source_table: str,
    target_mapping_tsv: str = "",
) -> tuple[pd.DataFrame, list[CenterMaskScorer]]:
    with open(tracks_json, encoding="utf-8") as handle:
        tracks = pd.DataFrame(json.load(handle))
    tracks = tracks[tracks["output_type"].isin(OUTPUT_CONFIGS)].copy()
    mapped_tracks = filter_tracks_by_target_mapping(tracks, source_table, target_mapping_tsv)
    tracks = mapped_tracks if not mapped_tracks.empty else filter_tracks_by_cell_type(tracks, cell_type)
    if tracks.empty:
        raise ValueError(f"No AlphaGenome tracks matched source_table={source_table} cell_type={cell_type}")
    if "target_description" not in tracks.columns:
        tracks["target_description"] = combined_track_text(tracks)
    tracks["local_index"] = tracks["local_index"].astype(int)
    tracks["index"] = tracks["index"].astype(int)
    tracks = tracks.sort_values(["output_type", "local_index", "index"]).reset_index(drop=True)

    scorers: list[CenterMaskScorer] = []
    for output_type_name in tracks["output_type"].drop_duplicates().tolist():
        output_type, width = OUTPUT_CONFIGS[output_type_name]
        scorers.append(
            CenterMaskScorer(
                requested_output=output_type,
                width=width,
                aggregation_type=AggregationType.DIFF_LOG2_SUM,
            )
        )
    return tracks, scorers


def make_policy(name: str) -> DtypePolicy:
    if name == "mixed":
        return DtypePolicy.mixed_precision()
    return DtypePolicy.full_float32()


def empty_failures_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "variant_id",
            "source_table",
            "cell_type",
            "chrom",
            "pos",
            "ref",
            "alt",
            "output_type",
            "error",
        ]
    )


@torch.no_grad()
def main() -> None:
    args = parse_args()
    if not args.weights:
        raise ValueError("Provide --weights or set ALPHAGENOME_PT_WEIGHTS")
    if not Path(args.weights).exists():
        raise FileNotFoundError(f"weights file not found: {args.weights}")

    rows = load_shard_rows(args)
    track_df, scorers = load_track_manifest(
        args.tracks_json,
        args.cell_type,
        args.source_table,
        args.target_mapping_tsv,
    )
    width = SUPPORTED_INTERVAL_WIDTHS[args.interval_width]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    shard_name = f"shard_{args.shard_index:05d}_{args.source_table}_{args.cell_type}"
    pred_path = outdir / f"{shard_name}.predictions.tsv.gz"
    summary_path = outdir / f"{shard_name}.variant_summary.tsv"
    fail_path = outdir / f"{shard_name}.failures.tsv"
    track_path = outdir / f"{args.cell_type}.track_manifest.tsv"
    track_df.to_csv(track_path, sep="\t", index=False)

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    model = AlphaGenome.from_pretrained(
        args.weights,
        device=device,
        dtype_policy=make_policy(args.dtype_policy),
    ).eval()
    scoring_model = VariantScoringModel(
        model=model,
        fasta_path=args.hg38_fa,
        default_organism=args.organism,
    )
    fa = pysam.FastaFile(args.hg38_fa)
    organism_index = scoring_model._resolve_organism_index(args.organism)

    predictions: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []

    tracks_by_output = {
        output_type_name: sub.sort_values(["local_index", "index"]).reset_index(drop=True)
        for output_type_name, sub in track_df.groupby("output_type", dropna=False)
    }

    for _, row in rows.iterrows():
        chrom = str(row["chrom"])
        pos1 = int(row["pos"])
        ref = str(row["ref"]).upper()
        alt = str(row["alt"]).upper()
        variant = Variant(
            chromosome=chrom,
            position=pos1,
            reference_bases=ref,
            alternate_bases=alt,
            name=str(row["variant_id"]),
        )
        try:
            interval = centered_interval(chrom, pos1, width, fa)
            fasta_ref = fa.fetch(chrom, pos1 - 1, pos1 - 1 + len(ref)).upper()
            if fasta_ref != ref:
                raise ValueError(f"Reference mismatch fasta={fasta_ref} expected={ref}")
            ref_outputs, alt_outputs = scoring_model.predict_variant(
                interval=interval,
                variant=variant,
                organism=args.organism,
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(
                {
                    "variant_id": row["variant_id"],
                    "source_table": row["source_table"],
                    "cell_type": row["cell_type"],
                    "chrom": chrom,
                    "pos": pos1,
                    "ref": ref,
                    "alt": alt,
                    "output_type": "ALL",
                    "error": str(exc),
                }
            )
            continue

        for scorer in scorers:
            output_enum = scorer.requested_output
            output_type_name = next(
                name for name, (enum_value, _) in OUTPUT_CONFIGS.items() if enum_value == output_enum
            )
            try:
                score = scorer.score(
                    ref_outputs=ref_outputs,
                    alt_outputs=alt_outputs,
                    variant=variant,
                    interval=interval,
                    organism_index=organism_index,
                )
                all_score_values = score.scores.detach().float().cpu().tolist()
                output_tracks = tracks_by_output[output_type_name]
                selected_score_values: list[float] = []
                for local_index in output_tracks["local_index"].astype(int).tolist():
                    if local_index < 0 or local_index >= len(all_score_values):
                        raise ValueError(
                            f"local_index out of bounds for {output_type_name}: "
                            f"local_index={local_index} n_scores={len(all_score_values)}"
                        )
                    selected_score_values.append(float(all_score_values[local_index]))
                for track_row, effect in zip(
                    output_tracks.to_dict(orient="records"),
                    selected_score_values,
                    strict=True,
                ):
                    rec = {
                        "source_table": row["source_table"],
                        "cell_type": row["cell_type"],
                        "variant_id": row["variant_id"],
                        "chrom": chrom,
                        "pos": pos1,
                        "ref": ref,
                        "alt": alt,
                        "is_snv": bool(row["is_snv"]),
                        "output_type": output_type_name,
                        "scorer": scorer.name,
                        "alphagenome_pt_effect": float(effect),
                        "interval_start": interval.start,
                        "interval_end": interval.end,
                        "interval_width": interval.width,
                        "track_index": int(track_row["local_index"]),
                        "global_track_index": int(track_row["index"]),
                    }
                    track_metadata = {
                        f"track_{key}" if key in PREDICTION_RECORD_KEYS else key: value
                        for key, value in track_row.items()
                    }
                    rec.update(track_metadata)
                    predictions.append(rec)
            except Exception as exc:  # noqa: BLE001
                failures.append(
                    {
                        "variant_id": row["variant_id"],
                        "source_table": row["source_table"],
                        "cell_type": row["cell_type"],
                        "chrom": chrom,
                        "pos": pos1,
                        "ref": ref,
                        "alt": alt,
                        "output_type": output_type_name,
                        "error": str(exc),
                    }
                )

        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    pred_df = pd.DataFrame(predictions)
    pred_df.to_csv(pred_path, sep="\t", index=False, compression="gzip")
    summary_df = summarize_long_predictions(
        pred_df,
        group_cols=["source_table", "cell_type", "variant_id", "chrom", "pos", "ref", "alt"],
        track_name_cols=["output_type", "description", "identifier", "name", "track_index"],
    )
    summary_df.to_csv(summary_path, sep="\t", index=False)
    if failures:
        fail_df = pd.DataFrame(failures)
    else:
        fail_df = empty_failures_frame()
    fail_df.to_csv(fail_path, sep="\t", index=False)

    print(f"weights={args.weights}")
    print(f"device={device}")
    print(f"wrote_predictions={pred_path}")
    print(f"wrote_summary={summary_path}")
    print(f"wrote_failures={fail_path}")
    print(f"wrote_track_manifest={track_path}")
    print(f"n_variants={len(rows)} n_prediction_rows={len(pred_df)} n_failures={len(fail_df)}")


if __name__ == "__main__":
    main()
