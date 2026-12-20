# Pair-supervised probes (Appendix C.3, Table C3)

Tests whether adding double-variant training examples to the frozen-representation ridge probes
improves held-out interaction prediction.

## Protocol

Everything matches the single-variant linear-probe protocol (`../../linear_probing/PROBING_PROTOCOL.yaml`,
v1.0.3) and `../../linear_probing/scripts/run_linear_probe.py`:

- **Representations:** frozen single-variant (`h(ALT) - h(REF)`) and four-haplotype pair embeddings
  (`z00, z10, z01, z11`) extracted by `../../linear_probing/production/extract_*.py` (Enformer, Borzoi,
  AlphaGenome) and `../../linear_probing/scripts/extract_{representations,pair_representations}.py`
  (NT: `layer_15` for Siraj, `layer_7` for Abell; Evo 2: `blocks.4` for both).
- **Splits:** the exact frozen 5-fold locus-grouped splits (`../../linear_probing/splits/`, seed
  `20260908`). In every outer fold, held-out evaluation pairs and all variants/pairs from their loci
  never enter training.
- **Training modes:**
  - `joint` (primary, Table C3): keep all outer-training single-variant examples and add double-variant
    examples mapping `h(AB) - h(REF)` to the measured joint effect `y_AB - y_REF` (`activity_altalt -
    activity_refref` on Siraj; `activity_joint` on Abell).
  - `epsilon` (direct-ε control): add double-variant examples mapping
    `h(AB) - h(A) - h(B) + h(REF)` to ref/alt-coded measured ε (`epsilon_activity` on Siraj;
    `mpra_epsilon` on Abell).
  - `epsilon_only` / `epsilon_official_only` (pair-only control): train on double-variant ε examples
    alone without single-variant examples.
- **Supervision schedule:** `0, 4, 8, 16, 40, 64, 80%` of all pairs (`0, 5, 10, 20, 50, 80, 100%` of
  outer training-fold pairs, nested deterministic order per fold).
- **Probe:** `StandardScaler` fit on training rows + ridge regression (`alpha in np.logspace(-6, 6, 13)`
  selected via 5-fold group-disjoint inner CV maximizing `(mean_inner_spearman, -mean_inner_rmse, -alpha)`).
  Implemented via exact sufficient-statistics Cholesky factorization (verified to `< 1e-10` against
  `sklearn.linear_model.Ridge(fit_intercept=True, solver="cholesky")`).
- **Evaluation:** out-of-fold four-haplotype contrast `f[h(AB)] - f[h(A)] - f[h(B)] + f[h(REF)]`
  scored by Spearman ρ against ref/alt-coded measured ε, with 2,000-resample paired locus-cluster
  bootstrap 95% CIs for `Δρ = ρ(80%) - ρ(0%)`.
  - **Siraj:** evaluated on the 143 T2 pairs (128 loci). For gLMs (NT, Evo 2), both the cell-type-specific
    probe evaluation (`t2_143`) and the 5-cell macro-averaged probe evaluation (`t2_143_macro5`, matching
    `../../linear_probing/scripts/run_pair_transfer.py` and `predictions/siraj_pairs.tsv.gz`) are reported.
  - **Abell:** evaluated on the uniform 5-model probing-QC intersection (`intersection_5model_1752`:
    1,752 pairs / 304 loci, matching Table C3; computed by `verify_recovered_probes.py`), on each
    model's full QC-passed SNV–SNV pair set (`probing_qc`: 1,752 pairs / 304 loci for Enformer &
    Borzoi; 1,753 / 305 for AlphaGenome; 1,762 / 306 for NT & Evo 2), and on the 1,673 common-set
    pairs (`common_1673`: 297 loci, matching Table A2).

## Files

| File | Description |
|---|---|
| `run_pair_supervised_probe.py` | Model-agnostic runner supporting all 5 models (`enformer`, `borzoi`, `alphagenome`, `nt`, `evo2`), both datasets (`siraj`, `abell`), and all modes (`joint`, `epsilon`, `epsilon_only`, `epsilon_official_only`) |
| `run_pair_supervised_probes.sbatch` | Parameterized Slurm launcher template |
| `summarize_table_c3.py` | Aggregates per-model `summary_*.tsv` outputs into Table C3 format |
| `verify_recovered_probes.py` | Reproducible verification script computing the uniform 5-model Abell `1,752`-pair intersection, `0%` baseline cross-checks vs `predictions/{siraj,abell}_pairs.tsv.gz`, and the AlphaGenome `float32` vs `float64` contrast check |
| `results/recovered_summary.tsv` | Full 10/10 `(dataset, model)` aggregate metrics (Spearman ρ across 0–80%, Δρ and 95% CIs; no per-pair Abell ground-truth values are redistributed) |
| `results/abell_intersection_1752_summary.tsv` | Uniform 5-model Abell intersection (`1,752` pairs / `304` loci, 0–80% ρ and 2,000-resample bootstrap 95% CIs) produced by `verify_recovered_probes.py` |
| `results/baseline_0pct_crosscheck.tsv` | `0%` single-only baseline cross-check against `predictions/{siraj,abell}_pairs.tsv.gz` across all 5 models on both datasets (including gLM `macro5` on Siraj) produced by `verify_recovered_probes.py` |
| `results/float32_vs_float64_check.tsv` | AlphaGenome `float32` per-haplotype `StandardScaler.transform` vs exact `float64` contrast verification on Siraj and Abell produced by `verify_recovered_probes.py --probing-root ...` |

## Usage

Run for one `(dataset, model)` pair (requires `probing_bench` conda env and extracted embeddings under
`$PROBING_ROOT/embeddings/`):

```bash
# Track model (Enformer, Borzoi, AlphaGenome)
python run_pair_supervised_probe.py \
  --dataset siraj \
  --model alphagenome \
  --probing-root "$PROBING_ROOT" \
  --out-dir "$PREDICTION_TABLES/pair_supervised_probes" \
  --workers 16

# gLM (NT or Evo 2; extract frozen embeddings first via paper/linear_probing/slurm/)
python run_pair_supervised_probe.py \
  --dataset abell \
  --model evo2 \
  --layer blocks.4 \
  --probing-root "$PROBING_ROOT" \
  --out-dir "$PREDICTION_TABLES/pair_supervised_probes" \
  --workers 16

# Aggregate all per-model summaries
python summarize_table_c3.py \
  --in-dir "$PREDICTION_TABLES/pair_supervised_probes" \
  --out "$PREDICTION_TABLES/pair_supervised_probes/table_c3_summary.tsv"

# Reproduce uniform 5-model Abell 1,752 intersection, 0% baseline cross-checks, and float32/float64 check
python verify_recovered_probes.py \
  --oof-dir "$PREDICTION_TABLES/pair_supervised_probes" \
  --predictions-dir ../../../predictions \
  --probing-root "$PROBING_ROOT" \
  --out-dir results
```

Via Slurm:

```bash
DATASET=siraj MODEL=borzoi sbatch run_pair_supervised_probes.sbatch
DATASET=siraj MODEL=nt LAYER=layer_15 sbatch run_pair_supervised_probes.sbatch
DATASET=siraj MODEL=evo2 LAYER=blocks.4 sbatch run_pair_supervised_probes.sbatch
```

## Verification summary (`results/recovered_summary.tsv`)

All **10/10 `(dataset, model)` combinations** (Enformer, Borzoi, AlphaGenome, NT, and Evo 2 on both
Siraj and Abell) were re-executed end-to-end with `run_pair_supervised_probe.py` (with NT `layer_7` /
`layer_15` and Evo 2 Siraj `blocks.4` frozen embeddings freshly extracted from the pinned checkpoints).
This module is an independent clean-room reimplementation of the Appendix C.3 protocol (exact `float64`
haplotype contrasts and inner-CV α re-selection at each pair fraction): while exact 4–80% point
estimates (e.g., Siraj `joint` Δρ ∈ `[−0.007, +0.010]` vs printed Table C3's `|Δρ| ≤ 0.003`) and Evo 2
Abell `0%` (`+0.029` vs printed `+0.020`) differ slightly from the printed Table C3, every 95% CI
includes zero and every qualitative conclusion of Appendix C.3 is reproduced across all 10/10 pairs.
Against the released `predictions/{siraj,abell}_pairs.tsv.gz`, the `0%` single-only baselines reproduce
`nt_linear_probe` to Pearson `r = 1.000000` on both Abell (`max_abs_diff = 8.09e-7`) and Siraj
(`macro5`, `max_abs_diff = 7.01e-6`), and `evo2_linear_probe` on Siraj (`macro5`) to Pearson
`r = 0.99984` (`T2 ρ = +0.3495` vs released `+0.3498`; full 12-row cross-check in
`results/baseline_0pct_crosscheck.tsv`).

Every re-executed model confirms Appendix C.3:
- **Siraj (`joint`, 143 T2 pairs / 128 loci):**
  - Enformer: `0.426 → 0.435` (`Δρ = +0.010 [-0.010, +0.030]`)
  - Borzoi: `0.465 → 0.463` (`Δρ = -0.002 [-0.013, +0.009]`)
  - AlphaGenome: `0.395 → 0.388` (`Δρ = -0.007 [-0.020, +0.005]`)
  - NT (`layer_15`): `macro5` `0.160 → 0.156` (`Δρ = -0.005 [-0.017, +0.008]`); cell-specific
    `0.120 → 0.119` (`Δρ = -0.001 [-0.011, +0.010]`)
  - Evo 2 (`blocks.4`): `macro5` `0.350 → 0.348` (`Δρ = -0.002 [-0.014, +0.010]`); cell-specific
    `0.350 → 0.342` (`Δρ = -0.008 [-0.026, +0.006]`)
  Every 95% CI includes zero. Direct-ε supervision (`epsilon`) likewise shows zero gain (`Δρ` between
  `-0.007` and `+0.001`), and ε-only probes (`epsilon_only` / `epsilon_official_only`) drop markedly
  below the single-only baselines (`ρ = -0.15` to `+0.27`).
- **Abell (`joint`, `probing_qc`):** Enformer `-0.058 → -0.060` (`Δρ = -0.002 [-0.008, +0.004]`),
  Borzoi `-0.014 → -0.021` (`Δρ = -0.007 [-0.017, +0.002]`), AlphaGenome `+0.003 → +0.001`
  (`Δρ = -0.002 [-0.010, +0.007]`), NT `+0.021 → +0.017` (`Δρ = -0.004 [-0.013, +0.005]`),
  Evo 2 `+0.032 → +0.031` (`Δρ = -0.001 [-0.010, +0.008]`).
  The +1 extra AlphaGenome pair (`chr13:114298467/114298468`, 66 kb from the chr13 q-telomere) and
  +10 extra NT/Evo 2 pairs (`chr13` q-end and `chr16` p-start) fall outside Enformer's (196 kb) and
  Borzoi's (524 kb) chromosome-boundary windows. Restricting all five models to the exact uniform
  **1,752-pair / 304-locus intersection** (`results/abell_intersection_1752_summary.tsv`, matching
  Table C3; confirmed by the released gLM pair predictions in
  `../../linear_probing/results/pair_transfer/`, which give `NT +0.0188 → 0.019` and
  `Evo 2 +0.0198 → 0.020` on this exact 1,752-pair set) gives identical null results (`Enformer -0.058 → -0.060`,
  `Borzoi -0.014 → -0.021`, `AlphaGenome +0.002 → +0.001` [`Δρ = -0.002 [-0.010, +0.007]`],
  `NT +0.019 → +0.015` [`Δρ = -0.004 [-0.013, +0.006]`], `Evo 2 +0.029 → +0.028`
  [`Δρ = -0.001 [-0.010, +0.008]`]), as does restricting to the 1,673 common-set pairs
  (`common_1673`, 297 loci; every 95% CI includes zero).

*Numerical note:* `run_pair_supervised_probe.py` computes the four-haplotype contrast in `float64`
directly on `(z11 - z10 - z01 + z00) / scale`, avoiding `float32` subtraction cancellation present on
28–29 near-constant channels (`std ≈ 7.0e-9`) in AlphaGenome when `StandardScaler.transform` is applied
separately to each `float32` haplotype vector. Applying the original `float32` `score_haplotypes` path
to the exact same outer-fold probes reproduces the released Siraj AlphaGenome `0%` correlation
(`0.393217`) to `2.47e-10` and Abell AlphaGenome (`-0.010861`) to `2.55e-10`
(`results/float32_vs_float64_check.tsv`), confirming that the `0.3954` vs `0.3932` (+0.0021) Siraj and
`-0.0045` vs `-0.0109` Abell offsets are purely `float64` vs `float32` arithmetic rather than a
protocol discrepancy. For Evo 2, small 0% offsets (`r = 0.99984` on Siraj `macro5`, `r = 0.9951` on
Abell `common_1673`) likewise reflect floating-point/hardware variation on tiny four-haplotype contrasts
without affecting any conclusion.
