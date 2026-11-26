#!/usr/bin/env python3
"""Full-vs-additive analysis for Nucleotide Transformer (NT), analogous in
STRUCTURE to run_pilot_model.py but different in MECHANISM, because NT is a
masked (not autoregressive) LM with a hard 12,282bp context ceiling -- far
below the other four models' windows, and with no native whole-sequence
likelihood.

Scalar definitions (summary in ../../docs/SCALAR_DEFINITIONS.md):

  - Window: 12,282bp, TSS-centered (half=6,141), chosen because it is exactly
    2047 non-overlapping 6-mer tokens + 1 CLS token = 2048 tokens, NT's exact
    context limit (`max_position_embeddings=2050`, `model_max_length=2048`).
  - Token/offset mapping is fixed and content-independent: genomic offset o
    (0-based within the window) belongs to token index `1 + o // 6` (token 0
    is always CLS). SNVs never change sequence length, so this mapping never
    shifts.
  - P_ref(g) := 0 by convention. Unlike the track-based models, NT's natural
    primitive is a log-likelihood RATIO (masked ALT vs masked REF), not a raw
    scalar -- so "0 variants -> 0 net score" is the natural reference point,
    and P_full/P_add/R keep exactly the same algebraic relationship
    (P_add = P_ref + additive terms, R = P_full - P_add) as the other models.
  - Isolated delta(g,v), one per unique (gene, variant) pair, computed ONCE
    on the pure-reference token sequence: mask token index
    `1 + offset(v)//6`, run one forward pass, delta(g,v) = logP(ALT hexamer
    at that position | masked reference context) - logP(REF hexamer | same
    masked reference context). This is exactly the ΔLL convention used
    for NT single-variant scoring (paper/zero_shot/glm_nt_evo2/score_nt.py),
    applied on our TSS-centered window instead of a variant-centered one.
  - Full/joint per-haplotype score: for haplotype h carrying variant set
    V_h, group by the (possibly fewer, if two variants share a 6-mer)
    distinct affected token positions T_h. Build the "haplotype-context"
    token sequence (every position in T_h set to its ACTUAL fully-mutated
    hexamer, from applying every variant in V_h at once -- reusing
    pilot_common.apply_variants for consistency with every other model in
    this project). Then, for each token in T_h, mask ONLY that one token
    (every other position -- including other affected tokens in T_h --
    stays at its haplotype-context value) and score
    joint(g,token,h) = logP(haplotype-context hexamer at that position |
    masked haplotype context) - logP(REF hexamer | same reference baseline
    as delta(g,v)). This is the "joint-context masked scoring" approved for
    this pilot: identical to the isolated case except the unmasked context
    around each scored position reflects the whole haplotype instead of pure
    reference, so co-occurring variants can influence each other's score --
    exactly where non-additivity should show up.
  - P_full(i,g) = 0.5 * sum over token in T_hap0|T_hap1 of joint(g,token,h)
    (mean of the two haplotypes' full-contribution sums, matching the other
    models' P_full = mean(hap0_pred, hap1_pred) with P_ref=0 baked in).
  - P_add(i,g) = 0.5 * sum over v in hap0|hap1 of delta(g,v) (dosage-weighted
    sum of ISOLATED deltas -- the same additive formula as the other models,
    with P_ref(g)=0).
  - R(i,g) = P_full(i,g) - P_add(i,g). By construction R=0 whenever a
    haplotype carries 0 or 1 variants (nothing to interact with); nonzero R
    requires >=2 variants on the SAME haplotype, whether or not they share a
    6-mer token.

This is NOT a true whole-sequence likelihood (that would need ~2048 masked
forward passes per sequence, computationally prohibitive at this project's
scale) -- it is a token-masking-based analogue, explicitly approximate, and
documented as such.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_common import ChromReader, apply_variants, load_samples  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NT_CHECKPOINT = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"
NT_WIDTH = 12_282  # 2047 * 6bp + 1 CLS token = 2048 tokens, NT's exact context ceiling
KMER = 6
N_TOKENS = 2048
BATCH_SIZE = 16  # 48 OOM'd on a 24GB GPU (attention_scores alone needs ~12GB at bs=48); 16 fits on 24GB+ GPUs


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-genes-tsv", default=str(ROOT / "manifests/pilot_100_genes.tsv"))
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--gene-ids-file", default="")
    ap.add_argument("--gene-limit", type=int, default=0)
    ap.add_argument("--out-dir", default=str(ROOT / "pilot_results/raw_nt"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def shard_genes(genes: pd.DataFrame, shard_index: int, num_shards: int) -> pd.DataFrame:
    shard_size = (len(genes) + num_shards - 1) // num_shards
    start = shard_index * shard_size
    end = min(len(genes), (shard_index + 1) * shard_size)
    return genes.iloc[start:end].reset_index(drop=True)


def hexamer_at(seq: str, token_idx: int) -> str:
    start = KMER * (token_idx - 1)
    return seq[start : start + KMER]


@torch.no_grad()
def masked_logprobs_batch(model, device: str, base_ids: np.ndarray, mask_positions: list[int]) -> np.ndarray:
    """base_ids: (2048,) token ids (haplotype- or reference-context, unmasked).
    mask_positions: list of token indices to score, one per batch row.
    Returns (len(mask_positions), vocab_size) log-probs at each row's masked position."""
    n = len(mask_positions)
    batch = np.tile(base_ids, (n, 1))
    for i, pos in enumerate(mask_positions):
        batch[i, pos] = MASK_ID
    ids = torch.from_numpy(batch).long().to(device)
    logits = model(input_ids=ids).logits  # (n, 2048, vocab)
    out = torch.log_softmax(logits, dim=-1)
    return np.stack([out[i, pos].float().cpu().numpy() for i, pos in enumerate(mask_positions)])


def score_positions(model, device: str, base_ids: np.ndarray, positions: list[int], batch_size: int) -> list[np.ndarray]:
    results = []
    for i in range(0, len(positions), batch_size):
        chunk = positions[i : i + batch_size]
        results.extend(masked_logprobs_batch(model, device, base_ids, chunk))
    return results


MASK_ID: int = None  # set in main() once the tokenizer is loaded


def main() -> None:
    global MASK_ID
    args = parse_args()
    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"

    print(f"loading NT ({NT_CHECKPOINT}) device={device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(NT_CHECKPOINT, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(NT_CHECKPOINT, trust_remote_code=True, dtype=torch.float32)
    model.eval().to(device)
    MASK_ID = tokenizer.mask_token_id

    genes = pd.read_csv(args.pilot_genes_tsv, sep="\t", dtype={"chromosome": str})
    if args.gene_ids_file:
        gene_ids = [l.strip() for l in Path(args.gene_ids_file).read_text().splitlines() if l.strip()]
        genes = genes[genes["gene_id"].isin(gene_ids)].reset_index(drop=True)
        if len(genes) != len(gene_ids):
            raise RuntimeError(f"{args.gene_ids_file}: expected {len(gene_ids)} genes, matched {len(genes)}")
    else:
        genes = shard_genes(genes, args.shard_index, args.num_shards)
    if args.gene_limit > 0:
        genes = genes.iloc[: args.gene_limit].reset_index(drop=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"nt_shard{args.shard_index:03d}"
    per_individual_path = out_dir / f"{tag}.per_individual.tsv.gz"
    per_gene_path = out_dir / f"{tag}.per_gene.tsv"
    if not args.resume:
        per_individual_path.unlink(missing_ok=True)
        per_gene_path.unlink(missing_ok=True)

    samples = load_samples()
    reader = ChromReader()
    per_gene_rows: list[dict] = []

    for gi, gene in genes.iterrows():
        t0 = time.time()
        data = reader.build_gene_data(gene["chromosome"], int(gene["TSS"]), NT_WIDTH, samples)
        ref_ids = tokenizer(data.ref_seq, return_tensors="np")["input_ids"][0]
        if len(ref_ids) != N_TOKENS:
            raise RuntimeError(f"{gene['gene_id']}: tokenized to {len(ref_ids)} tokens, expected {N_TOKENS}")

        # Reference baseline log-prob at each variant's token, from ONE batched
        # pass over the pure-reference sequence (mask id varies, context fixed).
        variant_token_idx = [1 + offset // KMER for offset, _ref, _alt in data.variants]
        ref_hexamers = [hexamer_at(data.ref_seq, t) for t in variant_token_idx]
        alt_hexamers_isolated = [
            hexamer_at(data.ref_seq, t)[: o % KMER] + alt + hexamer_at(data.ref_seq, t)[o % KMER + 1 :]
            for (o, _ref, alt), t in zip(data.variants, variant_token_idx)
        ]

        t_delta0 = time.time()
        delta_cache: dict[int, float] = {}
        if data.variants:
            logprob_rows = score_positions(model, device, ref_ids, variant_token_idx, BATCH_SIZE)
            for vi, (row, ref_hex, alt_hex) in enumerate(zip(logprob_rows, ref_hexamers, alt_hexamers_isolated)):
                ref_id = tokenizer.convert_tokens_to_ids(ref_hex)
                alt_id = tokenizer.convert_tokens_to_ids(alt_hex)
                delta_cache[vi] = float(row[alt_id] - row[ref_id])
        t_delta = time.time() - t_delta0

        # Unique haplotypes -> unique full-contribution score (joint masking).
        hap_full_cache: dict[frozenset, float] = {frozenset(): 0.0}
        n_full_evals = 0
        t_full0 = time.time()
        for varset in data.hap_variants.values():
            if varset in hap_full_cache:
                continue
            mutated_seq = apply_variants(data.ref_seq, data.variants, varset)
            token_positions = sorted({variant_token_idx[vi] for vi in varset})
            hap_ids = ref_ids.copy()
            for t in token_positions:
                hap_ids[t] = tokenizer.convert_tokens_to_ids(hexamer_at(mutated_seq, t))
            logprob_rows = score_positions(model, device, hap_ids, token_positions, BATCH_SIZE)
            total = 0.0
            for row, t in zip(logprob_rows, token_positions):
                ref_id = tokenizer.convert_tokens_to_ids(hexamer_at(data.ref_seq, t))
                hap_id = hap_ids[t]
                total += float(row[hap_id] - row[ref_id])
            hap_full_cache[varset] = total
            n_full_evals += len(token_positions)
        t_full = time.time() - t_full0

        gene_rows = []
        for s_idx, sample in enumerate(samples):
            hap0 = data.hap_variants[(s_idx, 0)]
            hap1 = data.hap_variants[(s_idx, 1)]
            p_full = 0.5 * (hap_full_cache[hap0] + hap_full_cache[hap1])
            add_sum = sum(delta_cache[v] for v in hap0) + sum(delta_cache[v] for v in hap1)
            p_add = 0.5 * add_sum
            gene_rows.append(
                {
                    "gene_id": gene["gene_id"],
                    "sample_id": sample,
                    "n_variants_hap0": len(hap0),
                    "n_variants_hap1": len(hap1),
                    "P_ref": 0.0,
                    "P_full": p_full,
                    "P_add": p_add,
                    "R": p_full - p_add,
                }
            )
        pd.DataFrame(gene_rows).to_csv(
            per_individual_path, sep="\t", index=False, compression="gzip",
            mode="a", header=not per_individual_path.exists(),
        )

        n_unique_haplotypes = len(hap_full_cache) - 1
        per_gene_rows.append(
            {
                "gene_id": gene["gene_id"],
                "gene_symbol": gene["gene_symbol"],
                "model": "nt",
                "n_unique_gene_variant_pairs": len(data.variants),
                "n_unique_full_haplotypes": n_unique_haplotypes,
                "n_isolated_forward_passes": len(data.variants),
                "n_full_forward_passes": n_full_evals,
                "n_reference_forward_passes": 0,
                "seconds_reference": 0.0,
                "seconds_isolated": t_delta,
                "seconds_full_haplotypes": t_full,
                "seconds_total": time.time() - t0,
            }
        )
        pd.DataFrame([per_gene_rows[-1]]).to_csv(
            per_gene_path, sep="\t", index=False, mode="a", header=not per_gene_path.exists()
        )
        print(
            f"gene={gene['gene_id']} ({gi + 1}/{len(genes)}) variants={len(data.variants)} "
            f"unique_haps={n_unique_haplotypes} t_delta={t_delta:.2f}s t_full={t_full:.2f}s",
            flush=True,
        )

    per_gene_df = pd.DataFrame(per_gene_rows)
    summary = {
        "model": "nt",
        "shard_index": args.shard_index,
        "n_genes": len(genes),
        "device": device,
        "total_isolated_forward_evals": int(per_gene_df["n_isolated_forward_passes"].sum()) if len(per_gene_df) else 0,
        "total_full_forward_evals": int(per_gene_df["n_full_forward_passes"].sum()) if len(per_gene_df) else 0,
        "total_seconds": float(per_gene_df["seconds_total"].sum()) if len(per_gene_df) else 0.0,
    }
    (out_dir / f"{tag}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
