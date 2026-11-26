# Paper pipeline

The complete pipeline behind the paper. It runs from the published MPRA tables and model checkpoints
through zero-shot scoring, linear probing and personal-genome prediction to every figure and table,
including the appendix analyses. To evaluate a model on the benchmark you do **not** need any of this;
use the top-level `epistasis-bench` package instead.

```
ground_truth/                        Siraj epsilon -> ref/alt harmonization (standalone, checked)
zero_shot/
  s2f_enformer_borzoi_alphagenome/   hg38 harmonization, manifests, track-model scoring (singles + 4-haplotype pairs)
  glm_nt_evo2/                       NT and Evo 2 likelihood scoring (singles + pairs)
linear_probing/                      labels, locus-grouped splits, representation extraction, ridge probes, pair transfer
personal_genomes/                    GEUVADIS full-haplotype vs additive prediction (T4)
analysis/scripts/                    common sets, main figures and tables, benchmark export
appendix/                            appendix analyses (B.1, C.3 forthcoming, E.4-E.7, F.2-F.4, Table A4)
```

## Setup

1. Create the environments in [../envs/](../envs/). [envs/README.md](../envs/README.md) says which step
   uses which environment and lists the two models installed from source.
2. Set the path variables:

   | Variable | Meaning |
   |---|---|
   | `PAPER_DIR` | this repository's `paper/` folder (Slurm launchers run code from here) |
   | `PROJECT_ROOT` | working directory: published MPRA tables, harmonized tables, raw model outputs, figure/table outputs |
   | `PREDICTION_TABLES` | organised prediction tables (per dataset / task / model, zero-shot and linear probe) read by the analysis and appendix scripts; appendix modules write to `$PREDICTION_TABLES/<module>/` |
   | `PREDICTION_TABLES_FULL` | the same tables with full provenance, read by a few analysis scripts |
   | `REF_DIR` | GRCh38 FASTA `hg38.p14.fa` (+ `.fai`) including alternate contigs, GENCODE annotation; hg19 for personal genomes |
   | `CONDA_ENVS` | root of the conda environments (`$CONDA_ENVS/<env>/bin/python`) |
   | `HF_HOME` | Hugging Face cache with the checkpoints in `envs/README.md` |
   | `EXTERNAL_DIR` | source checkouts (`alphagenome-pytorch`, `enformer-pytorch`, `chorus`) |
   | `PERSONAL_GENOME_ROOT` | the `personal_genomes/` folder (inputs and outputs are written beneath it) |
   | `PAPER_OUTPUTS` | figure/table outputs and the common sets (default `$PROJECT_ROOT/paper_outputs`) |
   | `PROBE_RESULTS` | linear-probe results: per-model out-of-fold predictions and summary CSVs (default `$PROJECT_ROOT/probe_results`) |
   | `PROBING_ROOT` | linear-probing working directory (labels, splits, embeddings); see `linear_probing/README.md` |
   | `CLUSTER_MODULES` | optional: modules to `module load` inside the Slurm scripts |

3. Slurm headers carry the placeholders `ACCOUNT`, `PARTITION` and `QOS`; replace them for your
   cluster. Logs are written to `logs/` relative to the submission directory, so create it first
   (`mkdir -p logs`) or pass `--output`/`--error` to `sbatch`. Model inference needs one GPU (24–48 GB;
   AlphaGenome at 1 Mb needs ~21 GB at batch size 1).

## Source data

The pipeline starts from the published resources below; the processed benchmark tables derived from
them are in [../data/](../data/) (sources and licences: [../data/README.md](../data/README.md)).

| Dataset | Source | Used for |
|---|---|---|
| Siraj et al. (2026) | Supplementary Tables (single-variant MPRA, diplotype pairs); Zenodo 10.5281/zenodo.15297965 | T1–T3 |
| Abell et al. (2022) | Supplementary Tables S4/S7; `github.com/nsabell/mpra-v2` | T1–T3 |
| Kircher et al. (2019) | saturation-mutagenesis MPRA; NCBI GEO GSE126550 | T1 |
| GEUVADIS | ArrayExpress E-GEUV-1 (phased 1000 Genomes genotypes, PEER-normalized LCL expression); gene list and samples from `github.com/ni-lab/personalized-expression-benchmark` | T4 |
| ENCODE MPRA counts | MPRAcount matrices for the Siraj libraries (35 files; accessions in `appendix/siraj_replicates/encode_count_matrix_manifest.tsv`) | Appendix E.6–E.7 |
| GTEx v8 | LCL eGenes (`appendix/t4_personal_genomes/external/`) | Appendix F.3 |

The harmonized hg38 pair tables are in [../data/harmonized/](../data/harmonized/); the Abell table and
the Abell probe labels are built by `../scripts/rebuild_abell.py` (Abell values are not redistributed). The frozen probe
labels and locus-grouped splits are in `linear_probing/labels/` and `linear_probing/splits/` (current
label versions and checksums: [linear_probing/README.md](linear_probing/README.md)). The 79 MB Siraj
label file is not shipped; `linear_probing/scripts/build_labels_and_splits.py` regenerates it.

## Pipeline

### 1. Ground truth and variant manifests
`zero_shot/s2f_enformer_borzoi_alphagenome/scripts/`
- `make_{siraj,abell}_full_single_variant_effect_hg38.py`: harmonize the published tables to hg38.
- `build_{siraj,abell}_full_variant_manifest.py`, `build_kircher_figure10_manifest.py`,
  `build_{siraj,abell}_pair_haplotype_manifest.py`: variant and pair manifests.
- `ground_truth/harmonize_siraj_epsilon.py`: converts Siraj's released ε (activity-recoded) to the
  ref/alt convention, with internal checks against the per-haplotype log2Skew estimates. It
  reproduces `data/harmonized/siraj_pair_level_table.hg38.tsv.gz` exactly. **Every Siraj T2 analysis
  depends on this step.**

### 2. Zero-shot scoring
**Track models** (`zero_shot/s2f_enformer_borzoi_alphagenome/`)
- Single variants: `run_{enformer,borzoi,alphagenome_pt}_variant_predictions.py`
  (launchers `run_{siraj,abell}_full_*_predictions.sbatch`, `run_kircher_figure10_*.sbatch`), shared
  helpers in `variant_prediction_common.py`, target lists in `resources/`.
- Pairs (REF, A, B, AB): `run_siraj_pair_haplotype_model_predictions.py`
  (launchers `run_{siraj,abell}_pair_haplotype_full.sbatch`).
- Merging and per-track summaries: `merge_prediction_shards_streaming.py`,
  `merge_{siraj,abell}_pair_haplotype_full_predictions.py`, `summarize_*`. Kircher Borzoi replicate
  ensembling: `summarize_kircher_figure10_borzoi_papermap.sh`.
- Cell-type track selection matches each alias as a whole token (see [../CHANGELOG.md](../CHANGELOG.md)
  for the K562 fix).
- The modality-balanced score (equal weight to DNase/ATAC and H3K tracks) is computed in
  `analysis/scripts/26_primary_modality_balanced_correlations.py`.

**Genome language models** (`zero_shot/glm_nt_evo2/`)
- `score_nt.py`: NT masked 6-mer log-likelihood ratio, 12,282 bp window, forward and reverse
  complement averaged; pairs score all four haplotypes, ε = S11 − S10 − S01 + S00.
- `score_evo2.py`: Evo 2 mean per-position log-likelihood, 8,192 bp window, forward strand.
- Launch with `run_score_{nt,evo2}.sbatch` (Slurm arrays, `--mode single|pair`).

  These scorers reimplement the procedure that produced the released NT/Evo 2 predictions and were
  checked against them on held-out samples. Sequence scores agree to within bfloat16 precision (NT
  single-variant ΔLL: r = 0.9997; NT pair S_h: median |diff| 0.01; Evo 2 sequence scores:
  |diff| < 4e-4). Evo 2 deltas and interaction contrasts are of order 1e-4, comparable to GPU/kernel-level
  numerical variation (batch size alone changes Evo 2 ε by up to 9e-5 on the same GPU), so they
  reproduce only approximately across hardware.

### 3. Linear probing (`linear_probing/`, protocol `PROBING_PROTOCOL.yaml` v1.0.3)
- Labels and splits: `scripts/build_labels_and_splits.py` (union-find locus groups, seed 20260908).
  Label corrections: `scripts/build_corrected_abell_labels.py` (Abell v1.0.2) and
  `qc/label_corrections/build_corrected_kircher_labels.py` (Kircher v1.0.3).
- Representations: Enformer/Borzoi/AlphaGenome `production/extract_*.py` (+ `extract_pairs_*.py`);
  NT/Evo 2 `scripts/extract_representations.py` (+ `extract_pair_representations.py`), six
  prespecified layers each. Provenance gate: `scripts/diagnose_capture_aliasing.py` +
  `record_aliasing_verdict.py`.
- Probe (identical for all five models): `scripts/run_linear_probe.py`. Features are standardized on the
  outer-training rows, and the ridge penalty is chosen by grouped inner cross-validation (nested 5×5;
  only the penalty is tuned). Per-layer sweep: `scripts/run_layer_sweep.py`.
- Pairs (T2/T3): the frozen single-variant probe is applied unchanged to the four haplotypes
  (`production/run_pair_transfer.py` for track models, `scripts/run_pair_transfer.py` for NT/Evo 2).
- Results assembly: `scripts/build_results_package.py`. Configuration summary:
  [linear_probing/README.md](linear_probing/README.md).

### 4. Personal genomes (`personal_genomes/`, T4)
Keep the `scripts/` / `scripts/pilot/` layout (paths are resolved relative to it).
- Inputs: `scripts/build_download_manifest.py`, `download_inputs.py`, `make_indexed_subset.py`,
  `build_core_manifests.py`.
- Gene sets: `scripts/pilot/select_pilot_genes.py` (100-gene pilot) and `select_confirmatory_genes.py`
  (seeded 400-gene confirmatory sample); burden counts `count_confirmatory_common_variants.py`. The fixed
  300-gene evaluation subset (`select_figure6_common_300.py`) is drawn from the 389 confirmatory genes
  that all five models could evaluate.
- Scoring: `scripts/pilot/run_pilot_model.py` + `model_adapters.py` (Enformer, Borzoi, AlphaGenome,
  Evo 2) and `run_pilot_nt.py` (NT); haplotype construction in `pilot_common.py`; launchers
  `run_{pilot,confirmatory}_full.sbatch`, `run_evo2_full.sbatch`, `run_pilot_nt_full.sbatch`.
- Merge and figure: `merge_5model_results.py`, `build_figure6_personal_genome.py`. Scalar
  definitions: `docs/SCALAR_DEFINITIONS.md`.

### 5. Common sets, figures and tables (`analysis/scripts/`)
`00_build_common_sets.py` fixes the evaluation units used everywhere (units scored by all five models
under both readouts). `sbatch/run_all_figures_common_sets.sbatch` then regenerates the main figures and
tables. `40_export_benchmark_release.py` writes the benchmark release (`data/benchmark/`,
`predictions/`) from the same loaders.

### 6. Appendix analyses (`appendix/`)
See [appendix/README.md](appendix/README.md).

## Paper item → script

Several script names and docstrings use an earlier figure/table numbering (e.g. `36_table_a2.py` writes
Table A3, `build_figure6_personal_genome.py` writes Figure 4). The table below gives the paper's numbering.

| Paper item | Script |
|---|---|
| Figure 1 (workflow schematic) | none (illustration) |
| Table 1 | `analysis/scripts/32_table1.py`; from the release: `tests/test_reproduce_paper.py` |
| Figure 2 (hierarchy gap), Table C2 (matched set) | `analysis/scripts/27_hierarchy_gap_modality_balanced.py` (uses `25_`, `26_`) |
| Figure 3 (single-variant benchmark) | `analysis/scripts/13_kircher_significant_only.py` (Kircher per-element table), `17_fixed_tracksets_significant_only.py`, `21_add_linear_probing_significant.py` |
| Figure 4, Table F1 (personal genomes) | `personal_genomes/scripts/pilot/build_figure6_personal_genome.py` (Table F1 re-checked by `appendix/t4_personal_genomes/01_initial_qc/`) |
| Table A2 (datasets) | `analysis/scripts/00_build_common_sets.py` |
| Table A3 (full results) | `analysis/scripts/36_table_a2.py`; from the release: `tests/test_reproduce_paper.py` |
| Table A4 (additional metrics) | `appendix/t3_labels_alt_metrics/scripts/06_extra_metrics.py` |
| Table B1 (AlphaGenome input length) | `appendix/context_length_sweep/` |
| Table C1 (gLM layer sweep) | `linear_probing/scripts/run_layer_sweep.py`, `plot_layer_sweep.py` |
| Table C3 (pair-supervised probes) | `appendix/pair_supervised_probes/` (to be added in a forthcoming update) |
| Figure D1 (variant prioritization) | `analysis/scripts/24_abell_style_variant_prioritization.py` |
| Figure E1 (interaction scatter) | `analysis/scripts/22_combined_pairwise_scatter.py` |
| Figure E2 (PR/ROC) | `analysis/scripts/23_combined_epistasis_pr.py`, `compose_epistasis_grid.py` |
| Figure E3 (prevalence sensitivity) | `analysis/scripts/19_epistasis_pr_negative_subsampling.py`, `34_negative_subsampling_combined_figure.py` |
| Table E1 (distance-partial T2) | `analysis/scripts/37_table_e1_distance_partial.py` (runs on the release files) |
| Figure E4 (distance) | `analysis/scripts/35_distance_magnitude_figure.py` |
| Distance baselines | `analysis/scripts/28_pairwise_baselines.py`, `29_distance_prevalence_figure.py`, `30_baseline_summary_figure.py` |
| Table E2 (track families) | `appendix/track_family_sensitivity/` |
| Table E3 (cross-cell-type control) | `appendix/cross_cell_type_control/` |
| Table E4 (T3 negatives) | `appendix/t3_labels_alt_metrics/scripts/02_label_strata.py`, `03_replicate_label_ceiling.py` |
| Table E5 (global nonlinearity) | `appendix/global_nonlinearity/protocol_v2/` |
| Table F2 (direct non-additivity) | `appendix/t4_personal_genomes/02_direct_nonadditivity/` |
| Table F3 (cis-genetic stratification) | `appendix/t4_personal_genomes/04_cis_signal_stratification/` |
| Table F4 (alternative T4 metrics) | `appendix/t3_labels_alt_metrics/scripts/04_ndcg.py`, `06_extra_metrics.py` |

## Scope notes
- Primary analyses use SNVs and SNV–SNV pairs; the scorers skip other variants and record the reason.
- No model is fine-tuned; probes are trained only on single-variant effects.
- Zero-shot T3 detection for the track models ranks pairs by the median predicted ε over all
  cell-type-matched tracks (`pair_summary.tsv`, read by `load_pair_interactions` in
  `analysis/scripts/common.py`). Zero-shot T1 and T2 use the modality-balanced accessibility + histone
  score.
