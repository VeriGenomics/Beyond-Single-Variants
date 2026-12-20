# Changelog

## 1.0.1

Camera-ready public release (ICLR 2027).

- **De-anonymization:** added author attribution and citation metadata (`README.md`, `CITATION.cff`, `LICENSE`).
- **Appendix A table numbering alignment:** aligned repository filenames, tests and documentation with the camera-ready manuscript numbering (Appendix A: Table A1 datasets, Table A2 full results [`results/paper_table_a2.tsv`], Table A3 additional metrics).
- **Appendix C.3 (`paper/appendix/pair_supervised_probes/`):** added the complete, model-agnostic pair-supervised probe implementation (`run_pair_supervised_probe.py`, `run_pair_supervised_probes.sbatch`, `summarize_table_c3.py`, `verify_recovered_probes.py`) and recovered verification outputs.
- **Documentation:** clarified in `paper/linear_probing/README.md` that `results/pair_transfer/pair_metrics_{nt,evo2}_siraj.tsv` archive pre-sign-harmonization outputs (`n=149`), while `epsilon_pred` is joined against ref/alt-harmonized `mpra_epsilon` in `predictions/siraj_pairs.tsv.gz`.

## 1.0.0

First public release.

**Abell et al. (2022) data** are not redistributed. Value-free key tables are shipped and
`scripts/rebuild_abell.py` rebuilds the tables from the authors' published files.

**Benchmark package.** `epistasis_bench` with task tables, baseline predictions for five models × two
readouts, the `epistasis-bench` CLI, and a test that reproduces Table 1 and Table A2 (formerly Table A3)
from the released files.

**Corrections relative to the earlier code supplement.** Both are reflected in the paper's current numbers.

- **Siraj ε sign.** Siraj et al. release the pairwise interaction effect after recoding each pair's
  alleles by measured activity. For 82 of 178 released non-additive pairs (64 of the 143 T2 pairs) it is
  the negative of the ref/alt contrast that models predict. All Siraj ε values are now ref/alt coded
  (`paper/ground_truth/harmonize_siraj_epsilon.py`; `paper/appendix/siraj_epsilon_sign_fix/`). Siraj T2
  changed substantially: AlphaGenome zero-shot ρ went from 0.07 to 0.40 with this fix alone, and to 0.375 together with the K562 fix below. T3 and Abell are unaffected.
- **K562 track selection.** Cell-type aliases were matched as substrings, so the K562 alias "hel"
  (HEL 92.1.7) also selected HeLa, epithelial, endothelial and other unrelated tracks. Aliases now
  match whole tokens only. This removed 252 Enformer, 429 Borzoi and 298 AlphaGenome K562 tracks; no
  other cell type changed. Existing predictions were filtered (no GPU rerun was needed) and every
  summary was regenerated.

**Added analyses.**
- AlphaGenome input length (Appendix B.1);
- pair-supervised probes (Appendix C.3; implementation added in 1.0.1);
- track families (E.4);
- cross-cell-type control (E.5);
- T3 label reliability (E.6);
- global reporter nonlinearity (E.7);
- direct non-additivity and cis-signal stratification of T4 (F.2–F.3);
- alternative metrics (Tables A3 and F4).
