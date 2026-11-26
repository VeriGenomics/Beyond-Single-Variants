# Benchmark data

## Task tables (`benchmark/`)

Every table holds the fixed **common set**: the units scored by all five baseline models under both
readouts, with ground truth (paper, Appendix A). Results on any other subset are not comparable with
the paper. Coordinates are hg38; `variant_key` = `chrom:pos:ref:alt`.

**Abell tables are built locally.** `abell_single_variant.tsv.gz`, `abell_pairs.tsv.gz` and
`harmonized/abell_pair_level_table.hg38.tsv.gz` are not distributed. Run `python scripts/rebuild_abell.py`
from the repository root (see [Abell rebuild](#abell-rebuild) below).

### `{siraj,abell}_single_variant.tsv.gz`: T1

| column | meaning |
|---|---|
| `variant_key`, `cell_type` | unit (Siraj: variant × cell type; Abell: GM12878 only) |
| `effect` | measured allelic effect, alt vs ref (Siraj `log2Skew`; Abell allelic log2 fold change) |
| `is_sig` | significant variant: Siraj emVar flag (FDR < 0.1, study's precomputed flag); Abell allelic hit (FDR < 0.05 on both the expression and allelic tests in at least one pool) |
| `locus_group`, `fold` | locus group (bootstrap cluster) and the 5-fold grouped split used for linear probes |

Siraj: 1,111,996 values (277,312 SNVs; A549, HCT116, HepG2, K562, SK-N-SH). Abell: 23,601 variants.
Nine Siraj SNVs (36 values, none significant) lift over to hg38 alternate contigs (`chr7_KI270803v1_alt`,
`chr8_KI270821v1_alt`, `chr14_KI270846v1_alt`). They are part of the common set, so scoring them requires
a reference that includes alternate contigs (e.g. the full GRCh38.p14 FASTA).

### `kircher_single_variant.tsv.gz`: T1

Saturation mutagenesis of 10 regulatory elements (12,466 SNVs). Columns: `element`, `variant_key`,
`effect` (log2 effect), `fdr` (BH within element), `is_sig` (FDR < 0.05), `locus_group`, `fold`.
T1 on Kircher is the mean over elements of the per-element |Spearman ρ| (elements with ≥ 10 variants).

### `{siraj,abell}_pairs.tsv.gz`: T2 and T3

One row per variant pair × cell type (Siraj 8,311 rows / 2,164 pairs; Abell 1,673 pairs, GM12878).

| column | meaning |
|---|---|
| `variant1`, `variant2`, `cell_type` | unit; variant order does not matter for any task |
| `distance` | inter-variant distance (bp) |
| `epsilon_official` | the study's reported interaction effect, **ref/alt convention** (Siraj: only for significantly non-additive pairs) |
| `epsilon_activity` | ref/alt contrast of the meta-analysed haplotype activities, available for every row (Abell: equals the published interaction coefficient) |
| `is_nonadditive` | the study's significant non-additivity call for this row |
| `t2_target` | T2 ground truth; missing for rows outside the T2 set |
| `locus_group`, `fold` | as above; both variants of a pair always share them |

- **T2 set.** Siraj: the 143 SNV–SNV pairs among the 180 significantly non-additive pairs that map to
  hg38 and have both variants in the single-variant set (`t2_target = epsilon_official`). Abell: all
  1,673 pairs (`t2_target` = published interaction coefficient).
- **T3 unit and label.** One unit per unordered pair. A pair is positive if it is called non-additive in
  any assayed cell type. The score is max |I| over that pair's rows. Siraj: 143 positives of 2,164
  (prevalence 0.066). Abell: 19 of 1,673.
- **T3 negatives** are pairs not called non-additive, not pairs shown to be additive. Appendix E.6 breaks
  down the 2,021 Siraj negatives. Only 51 (2.5%) are confirmed additive: the 95% CI of ε lies within
  ±0.25 in every active cell type.

### `geuvadis_t4_genes.tsv`: T4

The fixed 300-gene evaluation set (75 per common-variant-burden quartile), selected blind to expression
and model performance. Of a seeded, expression-blind random sample of 400 of the 3,259 genes with a
significant cis-eQTL, 389 could be evaluated by all five models. 75 genes per quartile were taken from
these by a deterministic hash rank. Columns:
`gene_id`, `chrom`, `tss_hg19`, `window_bp`, `n_common_snvs` (MAF ≥ 5% in the window),
`burden_quartile`. Expression, genotypes and the 421 individuals follow Huang et al. (2023); see
[paper/personal_genomes/](../paper/personal_genomes/).

## Conventions

**ε is ref/alt coded.** ε = y_AB − y_A − y_B + y_REF, where A and B are the alternative alleles. This is
the contrast every model predicts.

Siraj et al. release ε after reordering each pair's haplotypes by measured activity, with the
lowest-activity haplotype becoming the reference category. That reverses the sign for 82 of the 178
released non-additive pairs (64 of the 143 T2 pairs). The values here are restored to ref/alt.
Equivalently, ε = log2Skew(alt,alt) − log2Skew(alt,ref) − log2Skew(ref,alt) on the study's estimates
relative to REF. Magnitudes are unchanged.
[paper/ground_truth/harmonize_siraj_epsilon.py](../paper/ground_truth/harmonize_siraj_epsilon.py)
performs and checks this conversion from Siraj's released `haplos_ints.txt.gz`. **If you use Siraj's
released ε directly, flip it first.** Abell's released ε is already ref/alt coded.

**Splits.** Locus groups are connected components of locus/construct identifiers, assayed-pair
relationships and overlapping oligos. Both members of a pair, and every haplotype of a construct, fall in
the same group. Whole groups are assigned to five folds (seed 20260908), so no locus contributes to both
training and evaluation of a probe. The same groups are the clusters of the bootstrap CIs.

## Abell rebuild

`abell_keys/` holds value-free key tables: identifiers, hg38 and hg19 coordinates, locus groups, folds,
and each unit's row numbers in the published files. `scripts/rebuild_abell.py` downloads the published
files from github.com/nsabell/mpra-v2 (tag v1.0), verifies their SHA-256, and computes:

- **Single variants (Supplementary Table S4).** `effect` = mean of `log2FoldChange_allele` over the S4
  rows that lift over to the hg38 variant. `is_sig` = any of those rows with `padj_allele` < 0.05 and
  `padj_expr` < 0.05.
- **Pairs (haplotype model, `sumstats/haplotype/`).** ε = AlleleContrast `log2FoldChange`; activities from
  Expression and Allele1/2/3. Each value is the mean over the pair's rows; 9 of the 2,038 pairs have 4 or
  8 rows. Non-additive = AlleleContrast `padj` < 0.05 and any Allele1/2/3 `padj` < 0.05 in any of the
  pair's rows (19 pairs). The padj columns are the minimum over the pair's rows.

The rebuilt T1 table is byte-identical to the one used in the paper. In the other tables every label,
flag and non-float column is identical. Float columns differ from the paper's tables only at rounding
level: pair ε by at most 1.0e-14 (floating-point summation order), p-values by at most one unit in the
last place. Every published Abell metric reproduces (`tests/test_reproduce_paper.py`).

## Harmonized pair-level tables (`harmonized/`)

`siraj_pair_level_table.hg38.tsv.gz` and `abell_pair_level_table.hg38.tsv.gz` (the latter built by
`scripts/rebuild_abell.py`) hold every candidate
pair after hg38 liftover. They include the four haplotype activities, ε (Siraj: ref/alt
`mpra_epsilon`, plus the released value `mpra_epsilon_siraj_released` and `siraj_recode_sign`),
non-additivity calls, PIPs, liftover and reference checks. The task tables above are their common-set
subsets.

## Sources and licences

| Dataset | Source | Files in this repository | Licence of the source |
|---|---|---|---|
| Siraj et al. (2026), *Nature* | Supplementary Tables; Zenodo [10.5281/zenodo.15297965](https://doi.org/10.5281/zenodo.15297965) | `siraj_*` in `benchmark/`, `harmonized/`, `../predictions/`; Siraj splits in `../paper/linear_probing/splits/` (the label file is regenerated by `build_labels_and_splits.py`) | CC BY-NC 4.0 (Zenodo record); derived files are distributed under the same licence |
| Abell et al. (2022), *Science* | Supplementary Table S4 and haplotype-model summary statistics; [github.com/nsabell/mpra-v2](https://github.com/nsabell/mpra-v2) (tag v1.0) | not redistributed: value-free keys in `abell_keys/`; values are rebuilt locally by `scripts/rebuild_abell.py`. Our model predictions for Abell units are in `../predictions/` | no licence stated by the source |
| Kircher et al. (2019), *Nat. Commun.* | NCBI GEO [GSE126550](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE126550); [kircherlab.bihealth.org/satMutMPRA](https://kircherlab.bihealth.org/satMutMPRA/) | `kircher_*` in the same folders | public GEO deposit |
| GEUVADIS (Lappalainen et al., 2013); Huang et al. (2023) | ArrayExpress E-GEUV-1; gene list and samples from [github.com/ni-lab/personalized-expression-benchmark](https://github.com/ni-lab/personalized-expression-benchmark) (MIT) | `geuvadis_t4_genes.tsv`, `../predictions/geuvadis_t4_gene_summary.tsv` (gene-level only; no individual-level data) | open access |
| 1000 Genomes Project (2015) | phased genotypes | none (used by `../paper/personal_genomes/`) | open access |

The processed tables are provided for non-commercial research and benchmarking. Please cite the original
studies when you use them.
