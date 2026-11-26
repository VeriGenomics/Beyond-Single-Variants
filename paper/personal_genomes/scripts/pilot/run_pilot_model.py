#!/usr/bin/env python3
"""Run the full-vs-additive personal-genome pilot for one model on a shard of
the 100 pilot genes.

For each gene: one reference forward pass, one forward pass per unique
(gene, ALT variant) pair (cached), and one forward pass per unique full
personalized haplotype (cached and deduplicated across the 421 x 2
haplotypes). Sequences are built on the fly from the indexed VCFs and hg19;
no FASTA files are written.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_adapters import get_adapter, predict_sequence, predict_sequences  # noqa: E402
from pilot_common import ChromReader, apply_variants, load_samples  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def resolve_device(model_name: str, requested: str) -> str:
    """Enformer runs on TensorFlow, Borzoi/AlphaGenome on PyTorch -- each conda
    env only has one of the two installed, so GPU availability must be
    checked through whichever backend this model actually uses."""
    if requested == "cpu":
        return "cpu"
    if model_name == "enformer":
        import tensorflow as tf

        return "cuda" if tf.config.list_physical_devices("GPU") else "cpu"
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def gpu_name(device: str) -> str:
    if device != "cuda":
        return "cpu"
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else "cuda (unknown)"
    except Exception:
        return "cuda (unknown)"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["enformer", "borzoi", "alphagenome", "evo2"])
    ap.add_argument("--pilot-genes-tsv", default=str(ROOT / "manifests/pilot_100_genes.tsv"))
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument(
        "--gene-ids-file",
        default="",
        help="If set, process exactly these gene_ids (one per line) instead of using --shard-index/--num-shards. "
        "--shard-index is still used to name the output files.",
    )
    ap.add_argument("--gene-limit", type=int, default=0, help="0 = no limit; >0 restricts to first N genes of the shard (smoke test)")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Append to this shard's existing output files instead of resetting them first "
        "(for reprocessing a subset of genes, e.g. after fixing a bug that only failed on one gene).",
    )
    ap.add_argument("--out-dir", default=str(ROOT / "pilot_results/raw"))
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def shard_genes(genes: pd.DataFrame, shard_index: int, num_shards: int) -> pd.DataFrame:
    shard_size = (len(genes) + num_shards - 1) // num_shards
    start = shard_index * shard_size
    end = min(len(genes), (shard_index + 1) * shard_size)
    return genes.iloc[start:end].reset_index(drop=True)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.model, args.device)
    adapter = get_adapter(args.model)

    genes = pd.read_csv(args.pilot_genes_tsv, sep="\t", dtype={"chromosome": str})
    if args.gene_ids_file:
        gene_ids = [line.strip() for line in Path(args.gene_ids_file).read_text().splitlines() if line.strip()]
        genes = genes[genes["gene_id"].isin(gene_ids)].reset_index(drop=True)
        if len(genes) != len(gene_ids):
            raise RuntimeError(f"{args.gene_ids_file}: expected {len(gene_ids)} genes, matched {len(genes)}")
    else:
        genes = shard_genes(genes, args.shard_index, args.num_shards)
    if args.gene_limit > 0:
        genes = genes.iloc[: args.gene_limit].reset_index(drop=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.model}_shard{args.shard_index:03d}"
    per_individual_path = out_dir / f"{tag}.per_individual.tsv.gz"
    per_gene_path = out_dir / f"{tag}.per_gene.tsv"

    print(f"model={args.model} device={device} n_genes={len(genes)} width={adapter.width}", flush=True)
    model = adapter.load(device)
    samples = load_samples()
    reader = ChromReader()

    # Written incrementally, one gene at a time, so a timeout or crash keeps
    # every gene that finished instead of losing the whole shard's output.
    if not args.resume:
        if per_individual_path.exists():
            per_individual_path.unlink()
        if per_gene_path.exists():
            per_gene_path.unlink()
    per_gene_rows: list[dict[str, object]] = []

    for gi, gene in genes.iterrows():
        t_gene0 = time.time()
        data = reader.build_gene_data(gene["chromosome"], int(gene["TSS"]), adapter.width, samples)

        t0 = time.time()
        p_ref = predict_sequence(adapter, model, data.ref_seq, device)
        t_ref = time.time() - t0

        t0 = time.time()
        alt_seqs = [
            data.ref_seq[:offset] + alt + data.ref_seq[offset + 1 :] for offset, ref, alt in data.variants
        ]
        alt_preds = predict_sequences(adapter, model, alt_seqs, device)
        delta_cache: dict[int, float] = {vi: p_alt - p_ref for vi, p_alt in enumerate(alt_preds)}
        t_isolated = time.time() - t0
        n_isolated_passes = len(data.variants)

        hap_pred_cache: dict[frozenset, float] = {frozenset(): p_ref}
        t0 = time.time()
        new_hap_keys = [varset for varset in data.hap_variants.values() if varset not in hap_pred_cache]
        # dict preserves first-seen order and dedupes; iterate unique keys only
        seen: set = set()
        unique_new_haps = []
        for varset in new_hap_keys:
            if varset not in seen:
                seen.add(varset)
                unique_new_haps.append(varset)
        hap_seqs = [apply_variants(data.ref_seq, data.variants, varset) for varset in unique_new_haps]
        hap_preds = predict_sequences(adapter, model, hap_seqs, device)
        for varset, pred in zip(unique_new_haps, hap_preds):
            hap_pred_cache[varset] = pred
        n_full_passes = len(unique_new_haps)
        t_full = time.time() - t0

        gene_rows: list[dict[str, object]] = []
        for s_idx, sample in enumerate(samples):
            hap0 = data.hap_variants[(s_idx, 0)]
            hap1 = data.hap_variants[(s_idx, 1)]
            hap0_pred = hap_pred_cache[hap0]
            hap1_pred = hap_pred_cache[hap1]
            p_full = 0.5 * (hap0_pred + hap1_pred)
            add_sum = sum(delta_cache[v] for v in hap0) + sum(delta_cache[v] for v in hap1)
            p_add = p_ref + 0.5 * add_sum
            gene_rows.append(
                {
                    "gene_id": gene["gene_id"],
                    "sample_id": sample,
                    "n_variants_hap0": len(hap0),
                    "n_variants_hap1": len(hap1),
                    "hap0_pred": hap0_pred,
                    "hap1_pred": hap1_pred,
                    "P_ref": p_ref,
                    "P_full": p_full,
                    "P_add": p_add,
                    "R": p_full - p_add,
                }
            )
        pd.DataFrame(gene_rows).to_csv(
            per_individual_path,
            sep="\t",
            index=False,
            compression="gzip",
            mode="a",
            header=not per_individual_path.exists(),
        )

        n_unique_haplotypes = len(hap_pred_cache) - 1  # exclude the all-reference entry
        per_gene_rows.append(
            {
                "gene_id": gene["gene_id"],
                "gene_symbol": gene["gene_symbol"],
                "model": args.model,
                "n_unique_gene_variant_pairs": len(data.variants),
                "n_unique_full_haplotypes": n_unique_haplotypes,
                "n_isolated_forward_passes": n_isolated_passes,
                "n_full_forward_passes": n_full_passes,
                "n_reference_forward_passes": 1,
                "seconds_reference": t_ref,
                "seconds_isolated": t_isolated,
                "seconds_full_haplotypes": t_full,
                "seconds_total": time.time() - t_gene0,
            }
        )
        pd.DataFrame([per_gene_rows[-1]]).to_csv(
            per_gene_path, sep="\t", index=False, mode="a", header=not per_gene_path.exists()
        )
        print(
            f"gene={gene['gene_id']} ({gi + 1}/{len(genes)}) "
            f"variants={len(data.variants)} unique_haps={n_unique_haplotypes} "
            f"t_ref={t_ref:.2f}s t_isolated={t_isolated:.1f}s t_full={t_full:.1f}s",
            flush=True,
        )

    per_gene_df = pd.DataFrame(per_gene_rows)

    summary = {
        "model": args.model,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "n_genes": len(genes),
        "device": device,
        "gpu": gpu_name(device),
        "total_isolated_forward_passes": int(per_gene_df["n_isolated_forward_passes"].sum()) if len(per_gene_df) else 0,
        "total_full_forward_passes": int(per_gene_df["n_full_forward_passes"].sum()) if len(per_gene_df) else 0,
        "total_reference_forward_passes": int(per_gene_df["n_reference_forward_passes"].sum()) if len(per_gene_df) else 0,
        "total_seconds": float(per_gene_df["seconds_total"].sum()) if len(per_gene_df) else 0.0,
    }
    (out_dir / f"{tag}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {per_individual_path}")
    print(f"wrote {per_gene_path}")


if __name__ == "__main__":
    main()
