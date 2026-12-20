# Beyond Single Variants: a benchmark for regulatory epistasis in genomic sequence models

Genomic sequence models are almost always evaluated on variants tested one at a time. Real haplotypes
carry many variants per regulatory element, and regulatory grammar is not additive. This benchmark asks
whether models can **compose** variant effects. It is built from MPRA diplotype experiments that assay
all four haplotypes (REF, A, B, AB) of thousands of variant pairs, together with ~1.15M single-variant
measurements and 421 phased personal genomes.

> Official code and benchmark release for **[Beyond Single Variants: A Benchmark for Regulatory Epistasis in Genomic Sequence Models](https://openreview.net/forum?id=FVwIiNbeUM)** (ICLR 2027).
>
> 📄 **[Paper (OpenReview)](https://openreview.net/forum?id=FVwIiNbeUM)** · 📝 **[Blog Post](https://wenkaihann.github.io/blog/2026/12/17/can-genomic-ai-add-two-mutations/)**

| Task | Question | Data | Metric |
|---|---|---|---|
| **T1** single-variant regression | Does the model rank measured allelic effects? | Siraj (5 cell lines), Abell (LCL), Kircher (saturation mutagenesis) | Spearman ρ (all units / significant subset); Kircher: mean per-element \|ρ\| |
| **T2** interaction regression | Does the predicted four-haplotype contrast match the measured interaction ε? | Siraj 143 non-additive pairs; Abell 1,673 pairs | Spearman ρ |
| **T3** non-additive pair detection | Can the model find interacting pairs among all candidates? | Siraj 2,164 pairs (6.6% positive); Abell 1,673 pairs (19 positive) | AUROC, average precision |
| **T4** personal-genome compositional gain | Do full-haplotype predictions beat the model's own additive reconstruction? | GEUVADIS, 300 genes × 421 individuals | median Δρ<sub>g</sub>, % genes Δρ<sub>g</sub> > 0 |

The measured interaction of a pair (A, B) is

```
ε = y_AB − y_A − y_B + y_REF
```

and a model's predicted interaction is the same contrast applied to its scores of the four haplotypes:
`I = S_AB − S_A − S_B + S_REF`. All ε values in this benchmark use this ref/alt convention (see
[data/README.md](data/README.md#conventions) for why this matters for Siraj et al.'s released values).

## Quick start

```bash
git clone https://github.com/VeriGenomics/Beyond-Single-Variants.git && cd Beyond-Single-Variants
pip install -e ".[test]"    # numpy, pandas, scipy, scikit-learn (+ pytest)
python scripts/rebuild_abell.py    # builds the Abell tables from the authors' published files (see below)
epistasis-bench baselines --datasets abell kircher   # score the five released models + 1/distance
pytest tests/               # reproduces every Table 1 / Table A2 value from the released files
```

The package reads the task tables from `data/benchmark/` and the baseline predictions from `predictions/`
of the checkout. After a non-editable install, run it from the repository root or set
`EPISTASIS_BENCH_DATA` and `EPISTASIS_BENCH_PREDICTIONS`.

**Abell et al. (2022) data are not redistributed.** The repository ships value-free key tables
(`data/abell_keys/`). `scripts/rebuild_abell.py` downloads the authors' published files from
github.com/nsabell/mpra-v2 (tag v1.0), checks their SHA-256 and rebuilds the Abell task tables. Until
then, `epistasis-bench` and the tests skip Abell.

The Siraj single-variant baseline prediction table (`predictions/siraj_single_variant.tsv.gz`, 93 MB) is
omitted from git due to file size; it can be regenerated from the authors' published Siraj et al. (2026)
dataset ([Zenodo 10.5281/zenodo.15297965](https://doi.org/10.5281/zenodo.15297965)) via [paper/](paper/)
(see [predictions/README.md](predictions/README.md) and [data/README.md](data/README.md#sources-and-licences)).
Without that file, `epistasis-bench baselines` and `pytest` skip Siraj T1 baselines; everything else,
including scoring your own Siraj T1 predictions, runs directly from this repository.

### Score your own model

**Pairs (T2 + T3).** For every variant pair, give the predicted interaction contrast `I`:

```
variant1                variant2                cell_type   prediction
chr1:213987186:G:A      chr1:213987205:A:T      K562        0.0123
...
```

```bash
epistasis-bench evaluate --task pairs --dataset siraj --predictions my_pairs.tsv --bootstrap 2000
```

**Single variants (T1).** Give `variant_key` (`chrom:pos:ref:alt`, hg38), optionally `cell_type`, and
`prediction` (predicted alt − ref effect):

```bash
epistasis-bench evaluate --task t1 --dataset siraj --predictions my_variants.tsv
```

`cell_type` is optional: without it, one prediction per variant (or pair) is used in every cell type.
If given, it must use the benchmark's labels: `A549`, `HCT116`, `HepG2`, `K562`, `SK-N-SH` (Siraj) and
`GM12878` (Abell). Kircher predictions are matched on `variant_key`, optionally with `element`.
Variant order within a pair does not matter. Every benchmark unit must be covered. To rank T3 pairs by a
different score than the T2 contrast, add that column and pass `--t3-column`. T3 ranks each pair by the
maximum absolute value of its T3 score (by default the T2 contrast) over the pair's cell types. `--bootstrap N` adds
95% locus-cluster bootstrap CIs (the paper uses 2,000 resamples).

The variants and pairs to score are listed in [data/benchmark/](data/benchmark/). Sequence context
(window size, centring) is the model's own choice; the paper's choices are in Appendix B and
[paper/](paper/).

From Python:

```python
import epistasis_bench as eb
task = eb.load_pairs("siraj")
pred = eb.align_pairs(task, my_df, column="prediction")
eb.evaluate_pairs(task, pred, "siraj", n_boot=2000)
```

## Baseline results (Siraj)

| | Enformer | Borzoi | AlphaGenome | NT | Evo 2 | 1/distance |
|---|---|---|---|---|---|---|
| **Zero-shot** | | | | | | |
| T1 ρ, emVars | 0.356 | 0.410 | 0.460 | −0.044 | −0.026 | – |
| T2 ρ | 0.190 | 0.274 | 0.375 | −0.180 | 0.176 | 0.030 |
| T3 AUROC† | 0.632 | 0.655 | 0.659 | 0.584 | 0.501 | 0.619 |
| T3 AP† | 0.186 | 0.204 | 0.236 | 0.136 | 0.081 | 0.135 |
| **Linear probe** | | | | | | |
| T1 ρ, emVars | 0.683 | 0.657 | 0.728 | 0.445 | 0.614 | – |
| T2 ρ | 0.426 | 0.465 | 0.393 | 0.160 | 0.350 | −0.158 |
| T3 AUROC | 0.676 | 0.683 | 0.681 | 0.589 | 0.615 | 0.582 |
| T3 AP | 0.231 | 0.261 | 0.314 | 0.150 | 0.227 | 0.125 |

†For T3 detection, the zero-shot track models rank pairs by the median predicted interaction over all
cell-type-matched tracks: accessibility, histone and TF ChIP-seq, plus CAGE/RNA where available.
Their T1 and T2 scores weight accessibility and histone tracks equally (modality-balanced). See
[predictions/README.md](predictions/README.md).

Abell and Kircher: `epistasis-bench baselines --datasets abell kircher` and
[results/paper_table_a2.tsv](results/paper_table_a2.tsv). T4 per-gene results:
[predictions/geuvadis_t4_gene_summary.tsv](predictions/geuvadis_t4_gene_summary.tsv) (checked by the tests).

## Repository layout

```
src/epistasis_bench/   evaluation package (task definitions, metrics, CLI)
data/benchmark/        task tables: units, ground truth, labels, locus groups, folds
data/harmonized/       harmonized hg38 pair-level tables (Siraj ε in the ref/alt convention)
data/abell_keys/       value-free keys from which scripts/rebuild_abell.py rebuilds the Abell tables
scripts/               rebuild_abell.py
predictions/           per-unit predictions of the five baseline models (zero-shot + linear probe)
results/               paper values used by the reproduction test (Table A2)
tests/                 reproduction test (Table 1 / Table A2 / T4)
paper/                 full pipeline: scoring, probes, personal genomes, figures, appendix analyses
envs/                  pinned conda environments, model checkpoints, external code
```

## Reproducing the paper

`tests/test_reproduce_paper.py` recomputes every T1–T3 cell of Table 1 and Table A2 (5 models ×
2 readouts + 1/distance, 3 datasets) and the T4 rows of Table 1 from the released files (Abell after
`scripts/rebuild_abell.py`).
[paper/README.md](paper/README.md) documents the full pipeline from the published MPRA tables and model
checkpoints to every figure and table, including the appendix analyses.

## Data sources and licences

Code is released under the MIT licence ([LICENSE](LICENSE)). The data files are derived from published
studies and keep the terms of their sources. In particular, files derived from Siraj et al. (2026) are
under CC BY-NC 4.0, the licence of the original Zenodo record. Abell et al. (2022) values are not
redistributed; they are rebuilt locally from the authors' published files. Per-file sources and licences are in
[data/README.md](data/README.md#sources-and-licences), and third-party metadata is listed in [NOTICE](NOTICE).
Please cite the original studies when you use the benchmark.

## Citation

If you use this benchmark or code, please cite:

```bibtex
@inproceedings{feng2027beyond,
  title     = {Beyond Single Variants: A Benchmark for Regulatory Epistasis in Genomic Sequence Models},
  author    = {Feng, Junxi and Yang, Siying and Han, Wenkai},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://github.com/VeriGenomics/Beyond-Single-Variants}
}
```

Please also cite the original data studies (Siraj et al., 2026; Abell et al., 2022; Kircher et al., 2019; Lappalainen et al., 2013) listed in [data/README.md](data/README.md#sources-and-licences).
