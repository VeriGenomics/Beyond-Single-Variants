# Baseline predictions

Per-unit predictions of the five baseline models. Every file is **row-aligned with the matching task
table** in [data/benchmark/](../data/benchmark/): same rows, same order.

| file | rows | in this repo |
|---|---|---|
| `siraj_pairs.tsv.gz`, `abell_pairs.tsv.gz` | pair × cell type | yes (Abell ground truth: `scripts/rebuild_abell.py`) |
| `abell_single_variant.tsv.gz`, `kircher_single_variant.tsv.gz` | variant (× cell type) | yes |
| `siraj_single_variant.tsv.gz` | 1,111,996 variant × cell type | not in git (93 MB; regenerate via paper/) |
| `geuvadis_t4_gene_summary.tsv` | model × gene (300 genes) | yes |
| `all5_per_individual.tsv.gz` | 1,052,079 model × gene × individual (500 genes; covers all 300 T4 genes × 421 individuals) | not in git (39 MB; regenerate via paper/personal_genomes/) |
| `glm_probe_layers.tsv` | NT / Evo 2 probe layer per dataset | yes |

**Large files omitted from git.** Two large tables are omitted from git and can be regenerated locally from the original authors' published data:
- `siraj_single_variant.tsv.gz` (93 MB): regenerate from Siraj et al. (2026) ([Zenodo 10.5281/zenodo.15297965](https://doi.org/10.5281/zenodo.15297965)) using [`paper/zero_shot/`](../paper/zero_shot/) and [`paper/linear_probing/`](../paper/linear_probing/), then place in `predictions/` (or set `EPISTASIS_BENCH_PREDICTIONS`).
- `all5_per_individual.tsv.gz` (39 MB; T4 per-individual predictions, only needed by [`paper/appendix/t4_personal_genomes/`](../paper/appendix/t4_personal_genomes/), as gene-level T4 summaries are already included in `geuvadis_t4_gene_summary.tsv`): regenerate from the original open-access [1000 Genomes Project](https://www.internationalgenome.org/data) phased genotypes, GEUVADIS LCL RNA-seq ([ArrayExpress E-GEUV-1](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-GEUV-1)), and Huang et al. (2023) gene/sample lists ([github.com/ni-lab/personalized-expression-benchmark](https://github.com/ni-lab/personalized-expression-benchmark)) using [`paper/personal_genomes/`](../paper/personal_genomes/), and place at `$PROJECT_ROOT/sasse2023_fig1c_reproduction/pilot_results/final/all5_per_individual.tsv.gz`.

## Columns

`<model>_<readout>` for model ∈ {`enformer`, `borzoi`, `alphagenome`, `nt`, `evo2`} and readout ∈
{`zero_shot`, `linear_probe`}. Single-variant files hold the predicted alt − ref effect. Pair files hold
the predicted interaction contrast I = S_AB − S_A − S_B + S_REF.

**Zero-shot, track models (Enformer, Borzoi, AlphaGenome).**
- Cell-type-matched accessibility (DNase/ATAC) and histone-modification tracks.
- Pooled around the locus on the model's log scale (Enformer: central 3 bins, log(1+x); Borzoi:
  central 33 bins, log(1+x); AlphaGenome: central 501 bp, or 2,001 bp for histone tracks, log2(1+x)).
- The contrast is averaged within each modality, then the two modalities are weighted equally
  ("modality-balanced").
- Windows: Enformer 196,608 bp, Borzoi 524,288 bp, AlphaGenome 16,384 bp.
- Track manifests: `paper/zero_shot/s2f_enformer_borzoi_alphagenome/resources/`.

**`<model>_zero_shot_t3`** (pair files, track models only): the zero-shot **T3 detection score**.
- It is the median predicted interaction over all cell-type-matched tracks of the model, as listed in
  the track manifests. That is mostly TF ChIP-seq, plus histone, DNase/ATAC and, where available,
  CAGE/RNA.
- The pair's T3 score is then max |·| over its cell types.
- `epistasis-bench baselines` uses it for zero-shot T3; the modality-balanced `<model>_zero_shot`
  column is used for T2. This is how Table 1, Table A2 and Fig. E2 were computed.

**Zero-shot, gLMs.** These are sequence likelihoods, so the same score is used for every cell type.
- **NT** (Nucleotide Transformer v2 500M multi-species): masked 6-mer pseudo-log-likelihood in a
  12,282-bp window, averaged over both strands. The single-variant score is the log-likelihood ratio
  of ALT vs REF at the masked token.
- **Evo 2** (7B): mean per-position log-likelihood over an 8,192 bp window, forward strand. Evo 2
  contrasts are of order 1e-4, comparable to GPU-level numerical variation, so they reproduce only
  approximately on other hardware.

**Linear probe.**
- Ridge regression on frozen embeddings of a 200 bp window, trained only on single-variant effects
  (per dataset and per Siraj cell type), with 5-fold locus-grouped cross-validation. All values are
  out of fold.
- Pair predictions apply the same probe, unchanged, to the four haplotypes of each held-out pair.
- NT/Evo 2 use one layer per dataset (`glm_probe_layers.tsv`), chosen by out-of-fold single-variant ρ;
  T2/T3 never enter layer choice.
- Track models use a fixed pre-head embedding (paper, Appendix C).

**T4** (`geuvadis_t4_gene_summary.tsv`), one row per model and gene. Columns:
- `rho_full`, `rho_add`: Spearman correlations of the full-haplotype and additive predictions with
  observed expression across individuals;
- `delta_rho` = `rho_full − rho_add`;
- `n_individuals`: 421;
- `corr_full_add`: within-gene Spearman correlation of the full and additive predictions;
- `n_variants`, `n_unique_haplotypes`: variants and distinct haplotypes in the model's window;
- `gene_symbol`.

**T4 per-individual table** (`all5_per_individual.tsv.gz`, regenerated locally via `paper/personal_genomes/`): one row per model, gene
and 1000 Genomes / GEUVADIS sample (`model`, `gene_id`, `sample_id`, `n_variants_hap0`,
`n_variants_hap1`, `P_ref`, `P_full`, `P_add`, `R`, `hap0_pred`, `hap1_pred`; no observed expression
values).

Definitions: [paper/personal_genomes/docs/SCALAR_DEFINITIONS.md](../paper/personal_genomes/docs/SCALAR_DEFINITIONS.md).
