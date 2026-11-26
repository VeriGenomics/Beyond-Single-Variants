#!/usr/bin/env python3
"""Print the frozen P(i,g) scalar definition for each model, read directly
from model_adapters.py constants so this can never drift from the code that
actually runs."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_adapters as ma  # noqa: E402

TEXT = f"""# Frozen P(i,g) scalar definitions (100-gene pilot)

All three use the model's native forward pass (never a ref/alt "variant
effect" wrapper), so P_ref, delta(g,v), and P_full sit on the same scale and
can be added and subtracted directly.

## Enformer

- Input: {ma.WINDOWS['enformer']:,} bp, TSS at the exact center, integer-index
  encoding (A=0,C=1,G=2,T=3,N=4).
- Track: target index **5110** = `CAGE:B lymphoblastoid cell line GM12878
  (CNhs12333)`, unstranded. This is the exact track Huang et al.'s released
  script hard-codes (source_repo/enformer/run_enformer_all_predictions.py).
- Output-bin aggregation: `output["human"][0, 443:453, 5110].mean()` -- the
  10-bin window centered on bin 448 of 896, matching Huang's own "tss10"
  reduction (source_repo/enformer/run_enformer_reference.py).
- Per-haplotype scalar = that pooled mean. P_full(i,g) = mean(hap0, hap1).

## Borzoi

- Input: {ma.WINDOWS['borzoi']:,} bp, TSS at the exact center, one-hot (4, L)
  encoding.
- Tracks: indices **870 + 871** = `CAGE:GM12878 (CNhs12332)`, + and - strand,
  summed. (Verified against calico/borzoi's targets_human.txt: 870/871 are
  each other's `strand_pair`.)
- Output-bin aggregation: sum the two strand tracks, then mean over bins
  `[{ma.SNP_BIN_BORZOI - ma.BIN_RADIUS_BORZOI}:{ma.SNP_BIN_BORZOI + ma.BIN_RADIUS_BORZOI + 1}]`
  (33 bins centered on bin {ma.SNP_BIN_BORZOI}) --
  identical bin/radius already used and validated by the single-variant
  Borzoi runner (paper/zero_shot/s2f_enformer_borzoi_alphagenome/scripts/run_borzoi_variant_predictions.py).
- Per-haplotype scalar = that pooled sum-then-mean. P_full(i,g) = mean(hap0, hap1).

## AlphaGenome (local PyTorch port)

- Input: {ma.WINDOWS['alphagenome']:,} bp, TSS at the exact center, one-hot
  (L, 4) "NLC" encoding, 128bp-resolution CAGE head only
  (`resolutions=(128,)`, `return_scaled_predictions=False` i.e. experimental
  space).
- Tracks: local CAGE indices **156 + 429** (GM12878, + and - strand), summed.
- Output-bin aggregation: sum the two strand tracks, then mean over bins
  `[{ma.AG_CENTER_BIN - ma.AG_BIN_RADIUS}:{ma.AG_CENTER_BIN + ma.AG_BIN_RADIUS + 1}]`
  (9 bins centered on bin {ma.AG_CENTER_BIN} of 1024) -- a ~1.15kb window,
  chosen to match the physical scale of the Enformer (~1.28kb) and Borzoi
  (~1.06kb) pooling windows above. This pooling rule is fixed
  here for the pilot.
- Per-haplotype scalar = that pooled sum-then-mean. P_full(i,g) = mean(hap0, hap1).

## Common to all three

- P_ref(g): the same pooling function applied to the unmutated reference
  window (one forward pass per gene).
- delta(g,v) = P(reference-with-only-v) - P_ref(g), one forward pass per
  unique (gene, ALT variant) pair, computed once and cached.
- P_add(i,g) = P_ref(g) + 0.5 * sum_v dosage_v(i) * delta(g,v), where
  dosage_v(i) in {{0,1,2}} is how many of the individual's two haplotypes
  carry v. This is algebraically identical to averaging a per-haplotype
  additive reconstruction (P_ref + sum of that haplotype's deltas) across
  the two haplotypes -- see scripts/pilot/test_additive_bookkeeping.py for
  the exact QC proof, including that cis vs trans variant configurations are
  never confused.
- R(i,g) = P_full(i,g) - P_add(i,g).
- All three CAGE tracks are used as the closest trained proxy for LCL
  expression (matching Huang et al.'s Enformer methodology), not as a
  claim that CAGE and GEUVADIS RNA-seq are the same quantity -- rho_full and
  rho_add are Spearman rank correlations precisely because of this.
"""

if __name__ == "__main__":
    print(TEXT)
