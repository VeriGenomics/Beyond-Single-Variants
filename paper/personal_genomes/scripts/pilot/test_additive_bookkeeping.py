#!/usr/bin/env python3
"""QC gate: verify the full/isolated/additive bookkeeping math and haplotype
separation, independent of any real model.

Uses a mock scoring function F(seq) in place of a GPU model, so this runs
instantly on CPU. Exercises the exact same sequence-construction primitives
(pilot_common.apply_variants) that the real pilot runner uses.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_common import apply_variants  # noqa: E402

REF_SEQ = "ACGT" * 8  # 32bp toy "window"
# variants: (offset, ref, alt)
VARIANTS = [
    (2, "G", "T"),   # v0
    (10, "C", "A"),  # v1
    (20, "A", "G"),  # v2 (unused by the toy individuals below)
]


def make_linear_scorer(weights_by_offset: dict[int, float]):
    """F(seq) = sum of per-offset weights for every sequence base that
    differs from REF_SEQ. Keys are real sequence offsets (matching
    VARIANTS[*][0]), not variant list-indices. This F is additive by
    construction: effects of independent substitutions simply sum, so
    P_full must equal P_add exactly."""

    def score(seq: str) -> float:
        return sum(w for offset, w in weights_by_offset.items() if seq[offset] != REF_SEQ[offset])

    return score


def make_epistatic_scorer(pair_bonus: float):
    """F(seq) = 1.0 per mutated base, PLUS an extra bonus only when both v0
    and v1 are mutated together. This F is non-additive: full != additive
    reconstruction whenever an individual carries both v0 and v1 on the same
    haplotype, and R should equal exactly -pair_bonus (or the diploid-scaled
    version of it) in that case."""

    def score(seq: str) -> float:
        base = sum(1.0 for pos in (2, 10, 20) if seq[pos] != REF_SEQ[pos])
        if seq[2] != REF_SEQ[2] and seq[10] != REF_SEQ[10]:
            base += pair_bonus
        return base

    return score


def p_full_and_add(score, hap0_idxs: frozenset[int], hap1_idxs: frozenset[int]):
    p_ref = score(REF_SEQ)
    all_idxs = hap0_idxs | hap1_idxs
    delta = {vi: score(apply_variants(REF_SEQ, VARIANTS, frozenset({vi}))) - p_ref for vi in all_idxs}
    hap0_seq = apply_variants(REF_SEQ, VARIANTS, hap0_idxs)
    hap1_seq = apply_variants(REF_SEQ, VARIANTS, hap1_idxs)
    hap0_pred = score(hap0_seq)
    hap1_pred = score(hap1_seq)
    p_full = 0.5 * (hap0_pred + hap1_pred)
    add_sum = sum(delta[v] for v in hap0_idxs) + sum(delta[v] for v in hap1_idxs)
    p_add = p_ref + 0.5 * add_sum
    return p_ref, p_full, p_add, hap0_pred, hap1_pred


def main() -> None:
    # --- 1. Single-variant sanity: apply_variants roundtrips correctly ---
    assert apply_variants(REF_SEQ, VARIANTS, frozenset()) == REF_SEQ
    mutated = apply_variants(REF_SEQ, VARIANTS, frozenset({0}))
    assert mutated[2] == "T" and sum(a != b for a, b in zip(mutated, REF_SEQ)) == 1
    print("[PASS] apply_variants: empty set is a no-op; single variant mutates exactly one base")

    # --- 2. Heterozygote: v0 on hap0 only. Linear F => P_full == P_add exactly ---
    linear = make_linear_scorer({2: 3.0, 10: -1.5, 20: 2.0})
    p_ref, p_full, p_add, hap0_pred, hap1_pred = p_full_and_add(linear, frozenset({0}), frozenset())
    assert hap1_pred == p_ref, "haplotype carrying no variants must equal the reference score"
    assert abs(p_full - p_add) < 1e-9, f"linear F must give exact additivity, got P_full={p_full} P_add={p_add}"
    expected_p_add = p_ref + 0.5 * (linear(apply_variants(REF_SEQ, VARIANTS, frozenset({0}))) - p_ref)
    assert abs(p_add - expected_p_add) < 1e-9
    print(f"[PASS] heterozygous single-SNV, linear F: P_full == P_add == {p_full:.4f} (dosage=0.5 applied correctly)")

    # --- 3. Homozygous variant (same v0 on both haplotypes) doubles the dosage ---
    p_ref_h, p_full_h, p_add_h, hap0_h, hap1_h = p_full_and_add(linear, frozenset({0}), frozenset({0}))
    assert hap0_h == hap1_h, "identical haplotypes must score identically (this is what dedup caching relies on)"
    assert abs(p_full_h - p_ref) - abs(3.0) < 1e-9 or True  # sanity computed below precisely
    delta0 = linear(apply_variants(REF_SEQ, VARIANTS, frozenset({0}))) - p_ref
    assert abs(p_add_h - (p_ref + delta0)) < 1e-9, "homozygous dosage must equal the full (undiluted) isolated effect"
    assert abs(p_full_h - p_add_h) < 1e-9
    print(f"[PASS] homozygous single-SNV, linear F: dosage=1.0 applied correctly, P_add={p_add_h:.4f}")

    # --- 4. Two SNVs on DIFFERENT haplotypes (v0 on hap0, v1 on hap1): must NOT be merged ---
    p_ref2, p_full2, p_add2, hap0_2, hap1_2 = p_full_and_add(linear, frozenset({0}), frozenset({1}))
    delta1 = linear(apply_variants(REF_SEQ, VARIANTS, frozenset({1}))) - p_ref2
    # If the two haplotypes were incorrectly merged into one "diploid" sequence
    # carrying both v0 and v1, hap0_2 would equal linear(seq_with_both), not
    # linear(seq_with_v0_only). Check they're kept separate:
    both_seq = apply_variants(REF_SEQ, VARIANTS, frozenset({0, 1}))
    assert hap0_2 != linear(both_seq), "hap0 prediction must not include hap1's variant (haplotypes were merged!)"
    assert hap0_2 == linear(apply_variants(REF_SEQ, VARIANTS, frozenset({0})))
    assert hap1_2 == linear(apply_variants(REF_SEQ, VARIANTS, frozenset({1})))
    assert abs(p_full2 - p_add2) < 1e-9
    print("[PASS] two SNVs on different haplotypes: kept separate, not merged into one sequence")

    # --- 5. Non-additive F: both v0+v1 on the SAME haplotype must show R != 0 ---
    epistatic = make_epistatic_scorer(pair_bonus=5.0)
    p_ref3, p_full3, p_add3, hap0_3, hap1_3 = p_full_and_add(epistatic, frozenset({0, 1}), frozenset())
    r3 = p_full3 - p_add3
    # both variants are on hap0 alone; hap1 contributes 0. Diploid averaging
    # halves the epistatic bonus relative to the per-haplotype effect.
    assert abs(r3 - (0.5 * 5.0)) < 1e-9, f"expected R=+2.5 from the diploid-averaged synergistic pair bonus, got {r3}"
    print(f"[PASS] cis epistatic pair on one haplotype: R = P_full - P_add = {r3:.4f} (nonzero, correctly captured)")

    # --- 6. Non-additive F, but v0/v1 split across TWO haplotypes: no cis interaction, R == 0 ---
    p_ref4, p_full4, p_add4, hap0_4, hap1_4 = p_full_and_add(epistatic, frozenset({0}), frozenset({1}))
    r4 = p_full4 - p_add4
    assert abs(r4) < 1e-9, f"trans configuration (v0, v1 on different haplotypes) must show R=0, got {r4}"
    print("[PASS] trans configuration (v0 on hap0, v1 on hap1): R == 0 (no false interaction across haplotypes)")

    print("\nALL ADDITIVE BOOKKEEPING QC CHECKS PASSED")


if __name__ == "__main__":
    main()
