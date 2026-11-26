# Personal-genome (T4) scalar definitions

Each model produces a scalar gene score S(x) for a TSS-centred hg19 sequence x. The full prediction
for individual i and gene g averages the two phased haplotypes:

    P_full(i,g) = ½ [ S(x_ref ⊕ V_ig^(1)) + S(x_ref ⊕ V_ig^(2)) ]

The additive reconstruction sums the same model's isolated variant effects, weighted by dosage
d_igv ∈ {0, 1, 2}:

    P_add(i,g) = P_ref(g) + ½ Σ_v d_igv δ(g,v),   δ(g,v) = S(x_ref ⊕ {v}) − S(x_ref),   P_ref(g) = S(x_ref)

R(i,g) = P_full − P_add is the non-additive component. Per gene, ρ_full and ρ_add are Spearman
correlations with observed GEUVADIS expression across the 421 individuals, and Δρ_g = ρ_full − ρ_add.
Every score uses the model's native forward pass, so P_ref, δ and P_full are on the same scale.
`scripts/pilot/test_additive_bookkeeping.py` checks the dosage algebra, including cis vs trans
configurations.

| Model | Window (bp) | Scalar S(x) |
|---|---|---|
| Enformer | 393,216 | CAGE GM12878 (target 5110, CNhs12333), mean of output bins 443–452 around the centre bin. Official TF-Hub checkpoint `deepmind/enformer/1`, as in Huang et al. (2023) |
| Borzoi | 524,288 | CAGE GM12878 (targets 870 + 871, CNhs12332, both strands summed), mean of 33 bins centred on bin 3072 |
| AlphaGenome (PyTorch port) | 131,072 | CAGE GM12878 (local CAGE tracks 156 + 429, both strands summed), 128-bp resolution, mean of 9 bins centred on bin 512 (≈1.15 kb, comparable to the Enformer and Borzoi windows) |
| Evo 2 (7B) | 16,384 | mean per-token log-likelihood (`score_sequences`, `reduce_method="mean"`). The window is the largest that fits in GPU memory and stays practical for 300 genes × 421 individuals |
| Nucleotide Transformer v2 500M | 12,282 (2,047 6-mer tokens + CLS) | see below |

CAGE is used for the track models as the closest trained proxy for LCL expression, following Huang et
al. (2023). It is not a claim that CAGE and RNA-seq measure the same quantity; Spearman correlation is
used for that reason.

**Nucleotide Transformer.** NT has no tractable whole-sequence likelihood, so it uses token-masking
scores (`scripts/pilot/run_pilot_nt.py`).
- P_ref(g) = 0.
- The isolated effect δ(g,v) is the masked log-likelihood ratio, log P(ALT 6-mer) − log P(REF 6-mer),
  at the variant's token in the reference context.
- Joint scores are recomputed in haplotype context: each affected token is masked in turn while all
  other haplotype variants are retained.
- As a result NT's predictions are nearly additive by construction (paper, Appendix F.2).
