#!/usr/bin/env python3
"""Score Siraj variant pairs as four haplotypes with sequence models."""

from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import argparse
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pysam
import torch

from variant_prediction_common import (
    DEFAULT_BORZOI_TARGET_MAPPING_TSV,
    filter_tracks_by_cell_type,
    parse_borzoi_targets,
    read_borzoi_targets_text,
    select_borzoi_targets_by_cell_type,
    select_borzoi_targets_by_mapping,
)


PROJECT = _PROJECT_ROOT
BORZOI_TARGETS_URL = "https://raw.githubusercontent.com/calico/borzoi/main/examples/targets_human.txt"

ENFORMER_SEQ_LEN = 196_608
ENFORMER_TARGET_LENGTH = 896
ENFORMER_CENTER_BIN = ENFORMER_TARGET_LENGTH // 2

BORZOI_SEQ_LEN = 524_288
BORZOI_CENTER_BIN = 3072

ALPHAGENOME_WIDTHS = {"16kb": 2**14, "100kb": 2**17, "300kb": 2**18, "500kb": 2**19, "1mb": 2**20}
ALPHAGENOME_OUTPUT_CONFIGS = {
    "ATAC": ("atac", 501),
    "CAGE": ("cage", 501),
    "DNASE": ("dnase", 501),
    "PROCAP": ("procap", 501),
    "RNA_SEQ": ("rna_seq", 501),
    "CHIP_HISTONE": ("chip_histone", 2001),
    "CHIP_TF": ("chip_tf", 501),
}

_IDX_LUT = np.zeros(256, dtype=np.int8) + 4
for _base, _idx in {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}.items():
    _IDX_LUT[ord(_base)] = _idx


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["enformer", "borzoi", "alphagenome_pt"], required=True)
    ap.add_argument(
        "--manifest",
        default=str(PROJECT / "siraj_pair_haplotype_predictions/inputs/siraj_pair_haplotype_manifest.test20.tsv"),
    )
    ap.add_argument("--outdir", default=str(PROJECT / "siraj_pair_haplotype_predictions/model_smoke"))
    ap.add_argument("--tag", default="test20")
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--hg38_fa", default=str(_Path(_os.environ.get("REF_DIR", ".")) / "hg38.p14.fa"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--enformer_targets_tsv", default=str(PROJECT / "enformer_targets_human.tsv"))
    ap.add_argument("--enformer_model_name", default="EleutherAI/enformer-official-rough")
    ap.add_argument("--enformer_center_bins", type=int, default=3)
    ap.add_argument("--borzoi_model", default="johahi/borzoi-replicate-0")
    ap.add_argument("--borzoi_targets_txt", default=str(PROJECT / "borzoi_targets_human.txt"))
    ap.add_argument("--borzoi_target_mapping_tsv", default=DEFAULT_BORZOI_TARGET_MAPPING_TSV)
    ap.add_argument("--target_mapping_source_table", default="siraj")
    ap.add_argument("--borzoi_bin_radius", type=int, default=16)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument(
        "--alphagenome_tracks_json",
        default=str(_Path(_os.environ.get("EXTERNAL_DIR", ".")) / "chorus/oracles/alphagenome_source/alphagenome_tracks.json"),
    )
    ap.add_argument("--alphagenome_weights", default=os.environ.get("ALPHAGENOME_PT_WEIGHTS"))
    ap.add_argument("--alphagenome_interval_width", default="16kb", choices=sorted(ALPHAGENOME_WIDTHS))
    ap.add_argument("--alphagenome_dtype_policy", default="full", choices=["full", "mixed"])
    ap.add_argument("--alphagenome_resolution", type=int, default=128, choices=[1, 128])
    # [context-sweep addition] number of haplotypes per forward pass. 4 = original behaviour
    # (all four haplotypes in one batch). Smaller values only split the batch to fit long
    # inputs in GPU memory; AlphaGenome's RMSBatchNorm uses running statistics at inference,
    # so outputs do not depend on batch composition.
    ap.add_argument("--alphagenome_batch_size", type=int, default=4, choices=[1, 2, 4])
    # [context-sweep addition] also write every non-splice AlphaGenome track (4,992 human tracks,
    # all cell types) for all four haplotypes, scored with the identical centred-window rule, to a
    # per-shard .npz sidecar. Does not change the benchmark outputs.
    ap.add_argument("--save_all_tracks", action="store_true")
    return ap.parse_args()


def fetch_window_centered(fa: pysam.FastaFile, chrom: str, center_pos1: int, length: int) -> tuple[int, str]:
    half = length // 2
    start0 = (center_pos1 - 1) - half
    end0 = start0 + length
    chrom_len = fa.get_reference_length(chrom)
    left_pad = max(0, -start0)
    right_pad = max(0, end0 - chrom_len)
    start0_clamped = max(0, start0)
    end0_clamped = min(chrom_len, end0)
    seq = fa.fetch(chrom, start0_clamped, end0_clamped).upper()
    if left_pad:
        seq = "N" * left_pad + seq
    if right_pad:
        seq = seq + "N" * right_pad
    return start0, (seq + "N" * length)[:length]


def make_haplotypes(row: pd.Series, fa: pysam.FastaFile, length: int) -> tuple[int, int, int, dict[str, str]]:
    chrom = str(row["chrom1"])
    start0, ref_seq = fetch_window_centered(fa, chrom, int(row["pair_center_pos1"]), length)
    offset1 = int(row["pos1"]) - 1 - start0
    offset2 = int(row["pos2"]) - 1 - start0
    ref1, alt1 = str(row["ref1"]).upper(), str(row["alt1"]).upper()
    ref2, alt2 = str(row["ref2"]).upper(), str(row["alt2"]).upper()
    if ref_seq[offset1] != ref1:
        raise ValueError(f"var1 reference mismatch fasta={ref_seq[offset1]} expected={ref1}")
    if ref_seq[offset2] != ref2:
        raise ValueError(f"var2 reference mismatch fasta={ref_seq[offset2]} expected={ref2}")
    if len(ref1) != 1 or len(alt1) != 1 or len(ref2) != 1 or len(alt2) != 1:
        raise ValueError("pair haplotype runner currently supports SNV pairs only")

    seqs = {}
    for hap in ["00", "10", "01", "11"]:
        chars = list(ref_seq)
        if hap[0] == "1":
            chars[offset1] = alt1
        if hap[1] == "1":
            chars[offset2] = alt2
        seqs[hap] = "".join(chars)
    return start0, offset1, offset2, seqs


def seq_to_indices(seq: str) -> np.ndarray:
    return _IDX_LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)].astype(np.int64)


def seq_to_one_hot_channels_first(seq: str) -> np.ndarray:
    idx = _IDX_LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    one_hot = np.zeros((4, len(seq)), dtype=np.float32)
    valid = idx < 4
    one_hot[idx[valid], np.arange(len(seq))[valid]] = 1.0
    return one_hot


def seq_to_one_hot_channels_last(seq: str) -> np.ndarray:
    idx = _IDX_LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    one_hot = np.zeros((len(seq), 4), dtype=np.float32)
    valid = idx < 4
    one_hot[np.arange(len(seq))[valid], idx[valid]] = 1.0
    return one_hot


def compute_epsilon(scores: dict[str, float]) -> tuple[float, float, float, float]:
    delta1 = scores["10"] - scores["00"]
    delta2 = scores["01"] - scores["00"]
    delta12 = scores["11"] - scores["00"]
    epsilon = scores["11"] - scores["10"] - scores["01"] + scores["00"]
    return delta1, delta2, delta12, epsilon


def load_rows(args: argparse.Namespace) -> pd.DataFrame:
    rows = pd.read_csv(args.manifest, sep="\t")
    rows = rows.sort_values(["cell_type", "chrom1", "pos1", "pos2", "pair_id"]).reset_index(drop=True)
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f"--shard_index must be in [0, {args.num_shards}); got {args.shard_index}")
    shard_size = (len(rows) + args.num_shards - 1) // args.num_shards
    start = args.shard_index * shard_size
    end = min(len(rows), (args.shard_index + 1) * shard_size)
    return rows.iloc[start:end].copy()


def write_track_manifest(outdir: Path, model_name: str, cell_type: str, tracks: pd.DataFrame) -> None:
    path = outdir / f"{model_name}_{cell_type}.track_manifest.tsv"
    tracks.to_csv(path, sep="\t", index=False)


def load_enformer_tracks(args: argparse.Namespace, cell_type: str) -> pd.DataFrame:
    tracks = pd.read_csv(args.enformer_targets_tsv, sep="\t")
    if "target_index" not in tracks.columns and "index" in tracks.columns:
        tracks = tracks.rename(columns={"index": "target_index"})
    tracks = filter_tracks_by_cell_type(tracks, cell_type)
    if tracks.empty:
        raise ValueError(f"No Enformer tracks matched cell_type={cell_type}")
    return tracks.sort_values("target_index").reset_index(drop=True)


def load_borzoi_tracks(args: argparse.Namespace, cell_type: str) -> pd.DataFrame:
    text = read_borzoi_targets_text(args.borzoi_targets_txt, url=BORZOI_TARGETS_URL)
    targets = parse_borzoi_targets(text)
    mapped = select_borzoi_targets_by_mapping(
        targets,
        source_table=args.target_mapping_source_table,
        modalities=["dnase", "h3k"],
        mapping_tsv=args.borzoi_target_mapping_tsv,
    )
    if mapped.empty:
        mapped = select_borzoi_targets_by_cell_type(targets, cell_type)
    if mapped.empty:
        raise ValueError(f"No Borzoi tracks matched cell_type={cell_type}")
    return mapped.sort_values("target_index").reset_index(drop=True)


def combined_track_text(tracks: pd.DataFrame) -> pd.Series:
    cols = [c for c in ["output_type", "description", "identifier", "name", "cell_type", "chorus_type"] if c in tracks]
    return tracks[cols].fillna("").astype(str).agg(" | ".join, axis=1)


def filter_alphagenome_tracks_by_mapping(tracks: pd.DataFrame, mapping_tsv: str) -> pd.DataFrame:
    path = Path(mapping_tsv)
    if not path.exists():
        return pd.DataFrame()
    mapping = pd.read_csv(path, sep="\t")
    source_table = getattr(filter_alphagenome_tracks_by_mapping, "source_table", "siraj")
    hit = mapping[mapping["element"].astype(str).eq(source_table)]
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
    for output_type, pattern_col in output_to_pattern.items():
        pattern = str(row.get(pattern_col, "")).strip()
        if not pattern or pattern.lower() == "nan":
            continue
        masks.append(
            tracks["output_type"].astype(str).eq(output_type)
            & tracks["target_description"].map(
                lambda value: re.search(pattern, str(value), flags=re.IGNORECASE) is not None
            )
        )
    if not masks:
        return pd.DataFrame()
    mask = masks[0]
    for next_mask in masks[1:]:
        mask = mask | next_mask
    return tracks.loc[mask].copy()


def load_alphagenome_tracks(args: argparse.Namespace, cell_type: str) -> pd.DataFrame:
    with open(args.alphagenome_tracks_json, encoding="utf-8") as handle:
        tracks = pd.DataFrame(json.load(handle))
    tracks = tracks[tracks["output_type"].isin(ALPHAGENOME_OUTPUT_CONFIGS)].copy()
    filter_alphagenome_tracks_by_mapping.source_table = args.target_mapping_source_table
    mapped = filter_alphagenome_tracks_by_mapping(tracks, args.borzoi_target_mapping_tsv)
    tracks = mapped if not mapped.empty else filter_tracks_by_cell_type(tracks, cell_type)
    if tracks.empty:
        raise ValueError(f"No AlphaGenome tracks matched cell_type={cell_type}")
    if "target_description" not in tracks:
        tracks["target_description"] = combined_track_text(tracks)
    tracks["local_index"] = tracks["local_index"].astype(int)
    tracks["index"] = tracks["index"].astype(int)
    return tracks.sort_values(["output_type", "local_index", "index"]).reset_index(drop=True)


def append_pair_track_records(
    records: list[dict[str, object]],
    row: pd.Series,
    model: str,
    track_meta: dict[str, object],
    scores: dict[str, float],
    score_transform: str,
    interval_start: int,
    interval_end: int,
    offset1: int,
    offset2: int,
) -> None:
    delta1, delta2, delta12, epsilon = compute_epsilon(scores)
    rec = {
        "source_table": row["source_table"],
        "pair_id": row["pair_id"],
        "pair_row_index": int(row["pair_row_index"]),
        "cell_type": row["cell_type"],
        "model": model,
        "chrom": row["chrom1"],
        "pos1": int(row["pos1"]),
        "ref1": row["ref1"],
        "alt1": row["alt1"],
        "pos2": int(row["pos2"]),
        "ref2": row["ref2"],
        "alt2": row["alt2"],
        "distance": int(row["distance"]),
        "interval_start": interval_start,
        "interval_end": interval_end,
        "offset1": offset1,
        "offset2": offset2,
        "score_transform": score_transform,
        "S00": scores["00"],
        "S10": scores["10"],
        "S01": scores["01"],
        "S11": scores["11"],
        "pred_delta1": delta1,
        "pred_delta2": delta2,
        "pred_delta12": delta12,
        "predicted_epsilon": epsilon,
        "observed_epsilon_from_activity": row.get("observed_epsilon_from_activity"),
        "mpra_epsilon": row.get("mpra_epsilon"),
        "siraj_mpra_epsilon": row.get("mpra_epsilon"),
        "gene1": row.get("gene1"),
        "gene2": row.get("gene2"),
    }
    rec.update(track_meta)
    records.append(rec)


@torch.no_grad()
def run_enformer(args: argparse.Namespace, rows: pd.DataFrame, outdir: Path, device: str) -> pd.DataFrame:
    from enformer_pytorch import Enformer

    model = Enformer.from_pretrained(args.enformer_model_name).to(device).eval()
    fa = pysam.FastaFile(args.hg38_fa)
    records = []
    half_bins = max(0, args.enformer_center_bins // 2)
    lo = max(0, ENFORMER_CENTER_BIN - half_bins)
    hi = min(ENFORMER_TARGET_LENGTH, ENFORMER_CENTER_BIN + half_bins + 1)

    for cell_type, sub in rows.groupby("cell_type", dropna=False):
        tracks = load_enformer_tracks(args, str(cell_type))
        write_track_manifest(outdir, "enformer", str(cell_type), tracks)
        target_idxs = tracks["target_index"].astype(int).tolist()
        for _, row in sub.iterrows():
            start0, offset1, offset2, seqs = make_haplotypes(row, fa, ENFORMER_SEQ_LEN)
            batch = torch.from_numpy(np.stack([seq_to_indices(seqs[h]) for h in ["00", "10", "01", "11"]])).to(device)
            pred = model(batch)["human"][:, lo:hi, :][:, :, target_idxs].float().mean(dim=1).cpu().numpy()
            score_mat = np.log1p(np.clip(pred, a_min=0, a_max=None))
            for track_i, track_row in tracks.reset_index(drop=True).iterrows():
                scores = {h: float(score_mat[i, track_i]) for i, h in enumerate(["00", "10", "01", "11"])}
                meta = {
                    "target_index": int(track_row["target_index"]),
                    "target_description": " | ".join(str(v) for v in track_row.to_dict().values()),
                }
                append_pair_track_records(
                    records, row, "enformer", meta, scores, "log1p_center_mean", start0, start0 + ENFORMER_SEQ_LEN, offset1, offset2
                )
    return pd.DataFrame(records)


@torch.no_grad()
def run_borzoi(args: argparse.Namespace, rows: pd.DataFrame, outdir: Path, device: str) -> pd.DataFrame:
    from borzoi_pytorch import Borzoi

    model = Borzoi.from_pretrained(args.borzoi_model).to(device).eval()
    fa = pysam.FastaFile(args.hg38_fa)
    records = []
    lo = max(0, BORZOI_CENTER_BIN - args.borzoi_bin_radius)
    hi = BORZOI_CENTER_BIN + args.borzoi_bin_radius + 1
    autocast = torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(args.amp and str(device).startswith("cuda")))

    for cell_type, sub in rows.groupby("cell_type", dropna=False):
        tracks = load_borzoi_tracks(args, str(cell_type))
        write_track_manifest(outdir, "borzoi", str(cell_type), tracks)
        target_idxs = tracks["target_index"].astype(int).tolist()
        for _, row in sub.iterrows():
            start0, offset1, offset2, seqs = make_haplotypes(row, fa, BORZOI_SEQ_LEN)
            batch = torch.from_numpy(
                np.stack([seq_to_one_hot_channels_first(seqs[h]) for h in ["00", "10", "01", "11"]])
            ).to(device)
            with autocast:
                pred = model(batch).float()[:, target_idxs, lo:hi].mean(dim=2).cpu().numpy()
            score_mat = np.log1p(np.clip(pred, a_min=0, a_max=None))
            for track_i, track_row in tracks.reset_index(drop=True).iterrows():
                scores = {h: float(score_mat[i, track_i]) for i, h in enumerate(["00", "10", "01", "11"])}
                meta = {
                    "target_index": int(track_row["target_index"]),
                    "target_description": str(track_row["target_description"]),
                }
                append_pair_track_records(
                    records, row, "borzoi", meta, scores, "log1p_center_mean", start0, start0 + BORZOI_SEQ_LEN, offset1, offset2
                )
    return pd.DataFrame(records)


def make_alphagenome_policy(name: str):
    from alphagenome_pytorch.config import DtypePolicy

    return DtypePolicy.mixed_precision() if name == "mixed" else DtypePolicy.full_float32()


def center_mask_indices(seq_len_bins: int, center_offset_bp: int, width_bp: int, resolution: int) -> tuple[int, int]:
    start_bp = center_offset_bp - (width_bp // 2)
    end_bp = center_offset_bp + (width_bp // 2) + (width_bp % 2)
    lo = max(0, start_bp // resolution)
    hi = min(seq_len_bins, (end_bp - 1) // resolution + 1)
    return lo, hi


@torch.no_grad()
def run_alphagenome(args: argparse.Namespace, rows: pd.DataFrame, outdir: Path, device: str) -> pd.DataFrame:
    from alphagenome_pytorch import AlphaGenome

    if not args.alphagenome_weights:
        raise ValueError("Provide --alphagenome_weights or set ALPHAGENOME_PT_WEIGHTS")
    model = AlphaGenome.from_pretrained(
        args.alphagenome_weights,
        device=device,
        dtype_policy=make_alphagenome_policy(args.alphagenome_dtype_policy),
    ).eval()
    fa = pysam.FastaFile(args.hg38_fa)
    width = ALPHAGENOME_WIDTHS[args.alphagenome_interval_width]
    records = []

    # [context-sweep addition] all-track sidecar setup.
    all_order = ["ATAC", "DNASE", "CAGE", "PROCAP", "RNA_SEQ", "CHIP_HISTONE", "CHIP_TF"]
    all_scores, all_meta = [], []
    if args.save_all_tracks:
        with open(args.alphagenome_tracks_json, encoding="utf-8") as handle:
            all_tracks = pd.DataFrame(json.load(handle))
        all_tracks = all_tracks[all_tracks["output_type"].isin(all_order)].copy()
        all_tracks["local_index"] = all_tracks["local_index"].astype(int)
        all_tracks["_o"] = all_tracks["output_type"].map(all_order.index)
        all_tracks = all_tracks.sort_values(["_o", "local_index"]).drop(columns="_o").reset_index(drop=True)
        all_tracks.insert(0, "column", np.arange(len(all_tracks)))
        all_tracks["score_transform"] = all_tracks["output_type"].map(
            lambda o: f"log2_1p_center_sum_width{ALPHAGENOME_OUTPUT_CONFIGS[o][1]}_res{args.alphagenome_resolution}"
        )
        all_tracks.to_csv(outdir / "alphagenome_pt_all_tracks_manifest.tsv", sep="\t", index=False)
        all_local = {
            o: torch.as_tensor(g["local_index"].to_numpy(), dtype=torch.long)
            for o, g in all_tracks.groupby("output_type", sort=False)
        }

    for cell_type, sub in rows.groupby("cell_type", dropna=False):
        tracks = load_alphagenome_tracks(args, str(cell_type))
        write_track_manifest(outdir, "alphagenome_pt", str(cell_type), tracks)
        tracks_by_output = {
            output_type: group.sort_values(["local_index", "index"]).reset_index(drop=True)
            for output_type, group in tracks.groupby("output_type", dropna=False)
        }
        for _, row in sub.iterrows():
            start0, offset1, offset2, seqs = make_haplotypes(row, fa, width)
            batch = torch.from_numpy(
                np.stack([seq_to_one_hot_channels_last(seqs[h]) for h in ["00", "10", "01", "11"]])
            ).to(device)
            # [context-sweep addition] optional split of the 4-haplotype batch (see --alphagenome_batch_size).
            bs = args.alphagenome_batch_size
            if bs >= batch.shape[0]:
                outputs = model.predict(batch, 0, resolutions=(args.alphagenome_resolution,), channels_last=True)
            else:
                chunks = [
                    model.predict(batch[i : i + bs], 0, resolutions=(args.alphagenome_resolution,), channels_last=True)
                    for i in range(0, batch.shape[0], bs)
                ]
                needed = {ALPHAGENOME_OUTPUT_CONFIGS[str(o)][0] for o in tracks_by_output}
                if args.save_all_tracks:
                    needed |= {ALPHAGENOME_OUTPUT_CONFIGS[o][0] for o in all_order}
                outputs = {
                    key: {res: torch.cat([c[key][res] for c in chunks], dim=0) for res in chunks[0][key]}
                    for key in needed
                }
                del chunks
            center_offset = int(row["pair_center_pos1"]) - 1 - start0
            for output_type, output_tracks in tracks_by_output.items():
                output_key, mask_width = ALPHAGENOME_OUTPUT_CONFIGS[str(output_type)]
                output_dict = outputs[output_key]
                resolution = args.alphagenome_resolution
                if resolution not in output_dict:
                    resolution = 128
                pred = output_dict[resolution].float()
                lo, hi = center_mask_indices(pred.shape[1], center_offset, mask_width, resolution)
                selected = pred[:, lo:hi, :].sum(dim=1)
                score_mat = torch.log2(1.0 + torch.clamp(selected, min=0.0)).cpu().numpy()
                for _, track_row in output_tracks.iterrows():
                    local_index = int(track_row["local_index"])
                    scores = {h: float(score_mat[i, local_index]) for i, h in enumerate(["00", "10", "01", "11"])}
                    meta = {
                        "output_type": str(output_type),
                        "track_index": local_index,
                        "global_track_index": int(track_row["index"]),
                        "target_description": str(track_row["target_description"]),
                    }
                    append_pair_track_records(
                        records,
                        row,
                        "alphagenome_pt",
                        meta,
                        scores,
                        f"log2_1p_center_sum_width{mask_width}_res{resolution}",
                        start0,
                        start0 + width,
                        offset1,
                        offset2,
                    )
            if args.save_all_tracks:  # [context-sweep addition] same window/transform, every track
                mats = []
                for output_type in all_order:
                    output_key, mask_width = ALPHAGENOME_OUTPUT_CONFIGS[output_type]
                    output_dict = outputs[output_key]
                    resolution = args.alphagenome_resolution if args.alphagenome_resolution in output_dict else 128
                    pred = output_dict[resolution].float()
                    idx = all_local[output_type]
                    if int(idx.max()) >= pred.shape[-1]:
                        raise ValueError(f"{output_type}: track index {int(idx.max())} >= channels {pred.shape[-1]}")
                    lo, hi = center_mask_indices(pred.shape[1], center_offset, mask_width, resolution)
                    sm = torch.log2(1.0 + torch.clamp(pred[:, lo:hi, :].sum(dim=1), min=0.0))
                    mats.append(sm[:, idx.to(sm.device)])
                all_scores.append(torch.cat(mats, dim=1).cpu().numpy().astype(np.float32))
                all_meta.append(
                    (row["pair_id"], int(row["pair_row_index"]), str(row["cell_type"]), start0, start0 + width,
                     offset1, offset2, center_offset)
                )
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    if args.save_all_tracks:
        tag = f"{args.tag}_shard{args.shard_index:05d}_of{args.num_shards:05d}"
        meta = list(zip(*all_meta)) if all_meta else [[]] * 8
        np.savez(
            outdir / f"{tag}_all_tracks_scores.npz",
            scores=np.stack(all_scores) if all_scores else np.zeros((0, 4, 0), np.float32),  # (rows, hap 00/10/01/11, column)
            haplotypes=np.array(["00", "10", "01", "11"]),
            pair_id=np.array(meta[0], dtype=str),
            pair_row_index=np.array(meta[1], dtype=np.int64),
            cell_type=np.array(meta[2], dtype=str),
            interval_start=np.array(meta[3], dtype=np.int64),
            interval_end=np.array(meta[4], dtype=np.int64),
            offset1=np.array(meta[5], dtype=np.int64),
            offset2=np.array(meta[6], dtype=np.int64),
            center_offset=np.array(meta[7], dtype=np.int64),
        )
    return pd.DataFrame(records)


def main() -> None:
    import time  # [context-sweep addition] timing / peak-memory log line only

    t0 = time.time()
    args = parse_args()
    rows = load_rows(args)
    outdir = Path(args.outdir) / args.model
    outdir.mkdir(parents=True, exist_ok=True)
    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"

    if args.model == "enformer":
        pred_df = run_enformer(args, rows, outdir, device)
    elif args.model == "borzoi":
        pred_df = run_borzoi(args, rows, outdir, device)
    else:
        pred_df = run_alphagenome(args, rows, outdir, device)

    tag = f"{args.tag}_shard{args.shard_index:05d}_of{args.num_shards:05d}"
    pred_path = outdir / f"{tag}_pair_haplotype_predictions.tsv.gz"
    pred_df.to_csv(pred_path, sep="\t", index=False, compression="gzip")
    if pred_df.empty:
        by_pair = pd.DataFrame(columns=["model", "pair_id", "cell_type", "n_tracks", "mean_predicted_epsilon"])
    else:
        by_pair = (
            pred_df.groupby(["model", "pair_id", "cell_type"], dropna=False)
            .agg(n_tracks=("predicted_epsilon", "size"), mean_predicted_epsilon=("predicted_epsilon", "mean"))
            .reset_index()
        )
    by_pair.to_csv(outdir / f"{tag}_pair_haplotype_pair_summary.tsv", sep="\t", index=False)
    print(f"model={args.model} device={device}")
    print(f"wrote_predictions={pred_path}")
    print(
        f"tag={tag} shard_index={args.shard_index} num_shards={args.num_shards} "
        f"n_pairs={rows['pair_id'].nunique()} n_prediction_rows={len(pred_df)}"
    )
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else float("nan")
    print(
        f"context_sweep width={args.alphagenome_interval_width} bp={ALPHAGENOME_WIDTHS[args.alphagenome_interval_width]} "
        f"batch_size={args.alphagenome_batch_size} elapsed_s={time.time() - t0:.1f} peak_gpu_gib={peak:.2f}"
    )


if __name__ == "__main__":
    main()
