# Appendix analyses

Each module is a folder of scripts.
- **Code:** runs from the repository: the launchers call `$PAPER_DIR/appendix/<module>/...`.
- **Working directory:** inputs the module derives, plus `results/`, `tables/` and `figures/`, live in
  `$PREDICTION_TABLES/<module>/`.
- **Inputs:** the organised prediction tables under `$PREDICTION_TABLES`, the harmonized MPRA tables and
  paper outputs under `$PROJECT_ROOT`, and shared code from `../analysis/scripts/`.

Run every script through Slurm (`run_*.sbatch`, or your own launcher with the `analysis` environment;
create `logs/` in the submission directory first). Where a module re-derives a published number (Table 1
or an appendix table), it asserts that it reproduces it before reporting anything new.

| Module | Paper | What it does | Run order |
|---|---|---|---|
| `context_length_sweep/` | Appendix B.1, Table B1 | AlphaGenome zero-shot pair scoring at 16,384, 131,072, 262,144, 524,288 and 1,048,576 bp (GPU; `WIDTH` labels `16kb`, `100kb`, `300kb`, `500kb`, `1mb`); merge; evaluate T1–T3 at each width with paired bootstrap CIs | `run_context_sweep.sbatch` (array, `DATASET`, `WIDTH`) → `MERGE="16kb …" sbatch run_evaluate.sbatch` |
| `track_family_sensitivity/` | Appendix E.4, Table E2 | T2 per cell type with accessibility, histone, transcription and combined track families | `A0_audit.py` → `B1_family_scores.py` → `B2_evaluate.py` → `B3_gap_figures_tables.py` |
| `cross_cell_type_control/` | Appendix E.5, Table E3 | Scores each Siraj measurement with tracks from matched vs mismatched cell types (paired contrasts); K562 diagnostics | `C1` → `C2` (→ `D1`, `D2` diagnostics); needs `track_family_sensitivity/` B1 output |
| `siraj_replicates/` | input to E.6, E.7 | Downloads the 35 ENCODE MPRAcount matrices for the Siraj libraries (listed in `encode_count_matrix_manifest.tsv`), aggregates barcodes per replicate, builds pair × cell units, replicate split halves | `run_download_counts.sbatch` (array 1–35; `10_aggregate_encode_counts.py`) → `01` → `02` → `05` |
| `t3_labels_alt_metrics/` | Appendix E.6, Table E4; Table A3; Table F4 | Strata of T3 negatives (confirmed additive, weak signal, underpowered, inactive); replicate-split label reproducibility; NDCG and additional metrics for T2–T4 | `00_test_metrics.py` → `01` → `02` → `03` → `04` → `05` → `06` → `07` |
| `global_nonlinearity/` | Appendix E.7, Table E5 | Fits a global reporter nonlinearity g to the four-haplotype activities (locus-grouped CV, noise model from replicate counts); sign epistasis; rescores T2/T3 on the residual ε | `scripts/01` → `02` → `03` → `04` → `05` → (`06`–`19` diagnostics, convergence audit) → `protocol_v2/run_steps.py` → `step4_null.py` → `power_check.py` → `rescore.py` → `figures_and_table.py` |
| `t4_personal_genomes/` | Appendix F.1–F.3, Tables F2–F3 (re-checks F1) | QC of the T4 outputs; direct non-additivity q_g; stratification by PrediXcan held-out predictability and GTEx v8 eQTL features | `common/run_cis_pair_burden.sbatch`, `external/fetch_gtex_lcl_egenes.sbatch` → `01_initial_qc` → `02_direct_nonadditivity` → `04_cis_signal_stratification` |
| `pair_supervised_probes/` | Appendix C.3, Table C3 | Pair-supervised probes: double-variant training examples added to the single-variant probes (joint effect, direct ε, and ε-only controls) | `run_pair_supervised_probe.py` (`run_pair_supervised_probes.sbatch`) |
| `siraj_epsilon_sign_fix/` | Appendix A | Applies the ref/alt ε harmonization to every Siraj measured-ε column in the prediction tables (released value kept in `*_siraj_released`) and verifies it independently; also used by the context sweep's merge step | `fix_siraj_epsilon_sign.py` → `verify_fix.py` |

`global_nonlinearity/config/config.yaml` lists that module's inputs. In it, `pt:` paths are relative to
`$PREDICTION_TABLES`, `code:` paths to the repo's `paper/` folder, and the rest to `$PROJECT_ROOT`.
`t2_inputs.tsv` holds the T2 units with their four haplotype activities, in `pt:global_nonlinearity/inputs/`.
