#!/usr/bin/env python3
"""Merge per-shard outputs with streaming I/O instead of loading everything into memory."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True, help="Directory containing shard outputs")
    ap.add_argument("--outdir", required=True, help="Directory for merged outputs")
    ap.add_argument("--model_name", required=True)
    return ap.parse_args()


def open_text(path: Path, mode: str):
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", encoding="utf-8")
    return path.open(mode, encoding="utf-8")


def merge_text_tables(paths: list[Path], out_path: Path) -> tuple[int, int]:
    n_files = 0
    n_rows = 0
    header_written = False
    with open_text(out_path, "w") as out_handle:
        for path in sorted(paths):
            if not path.exists() or path.stat().st_size == 0:
                continue
            with open_text(path, "r") as in_handle:
                header = in_handle.readline()
                if not header:
                    continue
                if not header_written:
                    out_handle.write(header)
                    header_written = True
                n_files += 1
                for line in in_handle:
                    out_handle.write(line)
                    n_rows += 1
    if not header_written:
        out_path.write_text("", encoding="utf-8")
    return n_files, n_rows


def merge_track_tables(paths: list[Path], out_path: Path) -> tuple[int, int]:
    n_files = 0
    seen: set[str] = set()
    header = None
    rows: list[str] = []
    for path in sorted(paths):
        if not path.exists() or path.stat().st_size == 0:
            continue
        with path.open("r", encoding="utf-8") as in_handle:
            current_header = in_handle.readline()
            if not current_header:
                continue
            if header is None:
                header = current_header
            n_files += 1
            for line in in_handle:
                if line not in seen:
                    seen.add(line)
                    rows.append(line)
    with out_path.open("w", encoding="utf-8") as out_handle:
        if header is not None:
            out_handle.write(header)
            for line in rows:
                out_handle.write(line)
    return n_files, len(rows)


def main() -> None:
    args = parse_args()
    indir = Path(args.indir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    pred_paths = sorted(indir.glob("shard_*.predictions.tsv.gz"))
    summary_paths = sorted(indir.glob("shard_*.variant_summary.tsv"))
    failure_paths = sorted(indir.glob("shard_*.failures.tsv"))
    track_paths = sorted(indir.glob("*.track_manifest.tsv"))

    pred_out = outdir / "predictions.long.tsv.gz"
    summary_out = outdir / "variant_summary.tsv"
    failure_out = outdir / "failures.tsv"
    track_out = outdir / "track_manifest.tsv"
    meta_out = outdir / "merge_metadata.json"

    n_pred_files, n_pred_rows = merge_text_tables(pred_paths, pred_out)
    n_summary_files, n_summary_rows = merge_text_tables(summary_paths, summary_out)
    n_failure_files, n_failure_rows = merge_text_tables(failure_paths, failure_out)
    n_track_files, n_track_rows = merge_track_tables(track_paths, track_out)

    metadata = {
        "model_name": args.model_name,
        "indir": str(indir),
        "n_prediction_shards": n_pred_files,
        "n_summary_shards": n_summary_files,
        "n_failure_shards": n_failure_files,
        "n_track_files": n_track_files,
        "n_prediction_rows": n_pred_rows,
        "n_summary_rows": n_summary_rows,
        "n_failure_rows": n_failure_rows,
        "n_track_rows": n_track_rows,
    }
    meta_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"wrote_predictions={pred_out}")
    print(f"wrote_summary={summary_out}")
    print(f"wrote_failures={failure_out}")
    print(f"wrote_track_manifest={track_out}")
    print(f"wrote_metadata={meta_out}")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
