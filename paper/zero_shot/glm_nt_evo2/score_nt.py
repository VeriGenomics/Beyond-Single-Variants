#!/usr/bin/env python
"""Zero-shot Nucleotide Transformer v2 (500M multi-species) scores for single
variants and four-haplotype variant pairs.

Model: InstaDeepAI/nucleotide-transformer-v2-500m-multi-species,
revision 06615c1660c892fc199840c18123f8385b3542a8, EsmForMaskedLM with its
non-overlapping 6-mer tokenizer. Inference under bfloat16 CUDA autocast
(`--precision bf16`, the setting used for the released predictions).

Window: 12,282 bp = CLS + 2,047 non-overlapping 6-mers. A single variant sits
at local offset 6,141 (6-mer phase 3, token index 1,024 on both strands); a
pair window is centred on the pair midpoint (see glm_common.py).

Single variant (`--mode single`):
    The 6-mer token containing the variant is masked. REF and ALT windows are
    identical outside that token, so one masked forward pass per strand gives
        dLL = log P(ALT token | masked context) - log P(REF token | masked context).
    nt_score = mean(dLL_forward, dLL_reverse_complement)  (no sign flip).

Pair (`--mode pair`), haplotypes h in {00, 10, 01, 11}:
    For each strand and each variant locus, the 6-mer containing that locus is
    masked in haplotype h and the log probability of h's own token there is read
    off; the two locus terms are summed and the two strands averaged:
        S_h = mean_strand[ L(h, strand, locus1) + L(h, strand, locus2) ]
    predicted_epsilon = S11 - S10 - S01 + S00.
    Pairs whose two variants fall in the same 6-mer are flagged `shared_6mer`
    (scored, but excluded from primary analyses).

Run model inference under Slurm on a GPU node (see run_score_nt.sbatch).
"""
from __future__ import annotations

import argparse
import os
import sys

import pysam
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from glm_common import SkipVariant, Variant, pair_haplotypes, read_tsv, revcomp, shard, single_windows, write_tsv

MODEL_ID = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"
MODEL_REVISION = "06615c1660c892fc199840c18123f8385b3542a8"
CONTEXT = 12282
KMER = 6
EXPECTED_TOKENS = 1 + CONTEXT // KMER  # 2048
PAIR_ANCHOR = "midpoint"  # pair window centred on the pair midpoint, then phase-locked (see glm_common)


def token_index(offset: int) -> int:
    """Token index (after CLS) of the 6-mer containing window offset `offset`."""
    return 1 + offset // KMER


class NTScorer:
    def __init__(self, checkpoint: str, device: str, precision: str, batch_size: int):
        self.tok = AutoTokenizer.from_pretrained(checkpoint, revision=MODEL_REVISION, trust_remote_code=True)
        self.model = AutoModelForMaskedLM.from_pretrained(
            checkpoint, revision=MODEL_REVISION, trust_remote_code=True, torch_dtype=torch.float32)
        self.model.eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.precision = precision
        self.batch_size = batch_size
        self.mask_id = self.tok.mask_token_id

    def ids(self, seq: str) -> list[int]:
        ids = self.tok(seq, add_special_tokens=True, truncation=False)["input_ids"]
        if len(ids) != EXPECTED_TOKENS:
            raise SkipVariant(f"unexpected_token_length_{len(ids)}")  # e.g. N in window
        return ids

    def masked_logprobs(self, jobs: list[tuple[list[int], int]]) -> list[torch.Tensor]:
        """jobs: (input_ids, position_to_mask) -> log-softmax vector at that position."""
        out = []
        for i in range(0, len(jobs), self.batch_size):
            chunk = jobs[i:i + self.batch_size]
            batch = torch.tensor([ids for ids, _ in chunk], dtype=torch.long, device=self.device)
            pos = torch.tensor([p for _, p in chunk], device=self.device)
            rows = torch.arange(len(chunk), device=self.device)
            batch[rows, pos] = self.mask_id
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.precision == "bf16"):
                logits = self.model(input_ids=batch, attention_mask=torch.ones_like(batch)).logits
            logp = torch.log_softmax(logits.float(), dim=-1)[rows, pos, :].cpu()
            out.extend(logp)
        return out


def score_single(scorer: NTScorer, fasta: pysam.FastaFile, rows: list[dict], variant_col: str) -> list[dict]:
    offset = CONTEXT // 2
    t_fwd, t_rc = token_index(offset), token_index(CONTEXT - 1 - offset)
    records, jobs = [], []
    for row in rows:
        v = Variant.parse(row[variant_col])
        rec = {"variant_key": v.key, "context_length": CONTEXT, "score_status": "skip", "skip_reason": ""}
        try:
            ref_seq, alt_seq, start0, _ = single_windows(fasta, v, CONTEXT)
            ids = {"fwd_ref": scorer.ids(ref_seq), "fwd_alt": scorer.ids(alt_seq),
                   "rc_ref": scorer.ids(revcomp(ref_seq)), "rc_alt": scorer.ids(revcomp(alt_seq))}
        except SkipVariant as e:
            rec["skip_reason"] = str(e)
            records.append(rec)
            continue
        rec.update(sequence_start0=start0, mask_index_forward=t_fwd, mask_index_reverse=t_rc,
                   _ids=ids, _job=len(jobs))
        jobs += [(ids["fwd_ref"], t_fwd), (ids["rc_ref"], t_rc)]
        records.append(rec)
    logps = scorer.masked_logprobs(jobs)
    for rec in records:
        if "_job" not in rec:
            continue
        ids, j = rec.pop("_ids"), rec.pop("_job")
        fwd, rc = logps[j], logps[j + 1]
        s_f = float(fwd[ids["fwd_alt"][t_fwd]] - fwd[ids["fwd_ref"][t_fwd]])
        s_r = float(rc[ids["rc_alt"][t_rc]] - rc[ids["rc_ref"][t_rc]])
        rec.update(score_forward=s_f, score_reverse_complement=s_r, nt_score=(s_f + s_r) / 2, score_status="ok")
    return records


def score_pairs(scorer: NTScorer, fasta: pysam.FastaFile, rows: list[dict]) -> list[dict]:
    records, jobs = [], []
    for row in rows:
        v1, v2 = Variant.parse(row["variant1"]), Variant.parse(row["variant2"])
        rec = {"variant1": v1.key, "variant2": v2.key, "context_length": CONTEXT, "score_status": "skip", "skip_reason": ""}
        try:
            haps, start0, (o1, o2) = pair_haplotypes(fasta, v1, v2, CONTEXT, phase_lock=KMER, anchor=PAIR_ANCHOR)
            plan = {}
            for h, seq in haps.items():
                for strand, s, offs in (("forward", seq, (o1, o2)),
                                        ("reverse_complement", revcomp(seq), (CONTEXT - 1 - o1, CONTEXT - 1 - o2))):
                    ids = scorer.ids(s)
                    loci = [token_index(o) for o in offs]
                    plan[(h, strand)] = (ids, loci)
        except SkipVariant as e:
            rec["skip_reason"] = str(e)
            records.append(rec)
            continue
        rec["sequence_start0"] = start0
        rec["shared_6mer"] = token_index(o1) == token_index(o2)
        rec["_plan"] = {}
        for key, (ids, loci) in plan.items():
            rec["_plan"][key] = (ids, loci, len(jobs))
            # one masked pass per distinct affected token (a shared 6-mer is masked once)
            for t in dict.fromkeys(loci):
                jobs.append((ids, t))
        records.append(rec)
    logps = scorer.masked_logprobs(jobs)
    for rec in records:
        plan = rec.pop("_plan", None)
        if plan is None:
            continue
        per_h = {}
        for (h, strand), (ids, loci, j) in plan.items():
            distinct = list(dict.fromkeys(loci))
            lp = {t: float(logps[j + k][ids[t]]) for k, t in enumerate(distinct)}
            per_h.setdefault(h, {})[strand] = lp[loci[0]] + lp[loci[1]]
        for h, d in per_h.items():
            rec[f"S{h}_forward"] = d["forward"]
            rec[f"S{h}_reverse_complement"] = d["reverse_complement"]
            rec[f"S{h}"] = (d["forward"] + d["reverse_complement"]) / 2
        rec["delta1"] = rec["S10"] - rec["S00"]
        rec["delta2"] = rec["S01"] - rec["S00"]
        rec["delta12"] = rec["S11"] - rec["S00"]
        rec["predicted_epsilon"] = rec["S11"] - rec["S10"] - rec["S01"] + rec["S00"]
        rec["score_status"] = "ok"
    return records


SINGLE_COLUMNS = ["variant_key", "score_forward", "score_reverse_complement", "nt_score", "score_status",
                  "skip_reason", "context_length", "sequence_start0", "mask_index_forward", "mask_index_reverse"]
PAIR_COLUMNS = (["variant1", "variant2", "shared_6mer"]
                + [f"S{h}{s}" for h in ("00", "10", "01", "11") for s in ("", "_forward", "_reverse_complement")]
                + ["delta1", "delta2", "delta12", "predicted_epsilon", "score_status", "skip_reason",
                   "context_length", "sequence_start0"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["single", "pair"], required=True)
    ap.add_argument("--input", required=True, help="single: TSV with a variant-key column; pair: TSV with variant1, variant2")
    ap.add_argument("--variant-col", default="variant_key")
    ap.add_argument("--fasta", required=True, help="GRCh38 FASTA (indexed)")
    ap.add_argument("--checkpoint", default=os.environ.get("NT_CHECKPOINT", MODEL_ID),
                    help="HF model id or local snapshot directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    args = ap.parse_args()

    rows = shard(read_tsv(args.input), args.shard_index, args.n_shards)
    fasta = pysam.FastaFile(args.fasta)
    scorer = NTScorer(args.checkpoint, args.device, args.precision, args.batch_size)
    if args.mode == "single":
        records, cols = score_single(scorer, fasta, rows, args.variant_col), SINGLE_COLUMNS
    else:
        records, cols = score_pairs(scorer, fasta, rows), PAIR_COLUMNS
    write_tsv(args.out, records, cols)
    n_ok = sum(r["score_status"] == "ok" for r in records)
    print(f"{n_ok}/{len(records)} scored -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
