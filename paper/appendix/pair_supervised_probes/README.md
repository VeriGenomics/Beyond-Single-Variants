# Pair-supervised probes (Appendix C.3, Table C3)

**Status: code and outputs will be added in a forthcoming update.**

This module will reproduce Table C3: held-out interaction prediction (Spearman ρ between
ε̂ = S(AB) − S(A) − S(B) + S(REF) and ref/alt-coded ε) as double-variant training examples are added to the
single-variant ridge probes. The settings are:
- frozen representations and the same ridge readout as the main probes;
- the same locus-grouped five-fold splits (`paper/linear_probing/splits/`);
- double-variant pairs added at 0, 4, 8, 16, 40, 64 and 80% of all pairs;
- Δρ (80% − 0%) with 95% CIs from 2,000 locus-level bootstrap resamples.
