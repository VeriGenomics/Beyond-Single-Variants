#!/usr/bin/env python3
"""Independent verification of the Siraj epsilon sign fix (does not import siraj_sign.py).

For every file listed in fix_log.tsv as harmonised:
  1. same number of rows as the archived original;
  2. every original column except the measured one is byte-identical;
  3. <col>_siraj_released equals the original <col> exactly;
  4. every new measured value equals Siraj's own ref/alt contrast aa - ar - ra (haplos_ints
     log2Skew_meta columns) of the released row with that exact released value (value-matched,
     so the check does not depend on any key mapping); rows without a measured value are unchanged.
Then: linear-probe task2 metrics recomputed from the fixed tables; end-to-end T2 on the paper's 143
units using the fixed ground-truth table; sign-subgroup sanity check; header scan for leftovers.
Writes verification_report.tsv.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = _PT
FIX = ROOT / "siraj_epsilon_sign_fix"
ARCHIVE = Path(str(_PROJECT_ROOT / "archive/prediction_tables_pre_siraj_sign_fix"))
MISSING = {"", "NA", "nan", "NaN", "None", "<NA>"}
report = []


def ok(check: str, passed: bool, detail: str = "") -> None:
    report.append({"check": check, "passed": bool(passed), "detail": detail})
    print(("PASS " if passed else "FAIL ") + check + ("  | " + detail if detail else ""), flush=True)


# Siraj's own numbers, read directly
hi = pd.read_csv(FIX / "inputs" / "haplos_ints.txt.gz", sep="\t")
refalt = (hi["altalt_log2Skew_meta"] - hi["altref_log2Skew_meta"] - hi["refalt_log2Skew_meta"]).to_numpy()
diff = hi["diff"].to_numpy()
ok("Siraj: |released diff| == |ref/alt contrast| for all 180", np.allclose(np.abs(diff), np.abs(refalt), atol=1e-12))
ok("Siraj: released diff values are unique (value matching is unambiguous)", len(np.unique(np.round(diff, 12))) == len(diff))


def expected_from_released(vals: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan)
    for i, v in enumerate(vals):
        j = np.where(np.abs(diff - v) < 1e-9)[0]
        if len(j) != 1:
            raise SystemExit(f"released value {v} matches {len(j)} Siraj rows")
        out[i] = refalt[j[0]]
    return out


log = pd.read_csv(FIX / "fix_log.tsv", sep="\t")
for r in log[log["status"] == "harmonised"].itertuples():
    rel = Path(r.file)
    new_p, old_p = ROOT / rel, ARCHIVE / rel
    cols = r.columns.split(",")
    rd = dict(sep="\t", dtype=str, keep_default_na=False, chunksize=1_000_000)
    n_new = n_old = n_meas = n_flip = 0
    identical = released_ok = value_ok = untouched_ok = True
    for a, b in zip(pd.read_csv(old_p, **rd), pd.read_csv(new_p, **rd)):
        n_old += len(a)
        n_new += len(b)
        other = [c for c in a.columns if c not in cols]
        identical &= a[other].reset_index(drop=True).equals(b[other].reset_index(drop=True))
        for c in cols:
            released_ok &= (a[c].to_numpy() == b[f"{c}_siraj_released"].to_numpy()).all()
            m = ~a[c].isin(MISSING).to_numpy()
            untouched_ok &= (a[c].to_numpy()[~m] == b[c].to_numpy()[~m]).all()
            if m.any():
                old_v = a[c].to_numpy()[m].astype(float)
                new_v = b[c].to_numpy()[m].astype(float)
                value_ok &= np.allclose(new_v, expected_from_released(np.unique(old_v))[np.searchsorted(np.unique(old_v), old_v)], atol=1e-9, rtol=0)
                n_meas += int(m.sum())
                n_flip += int((np.sign(new_v) != np.sign(old_v)).sum())
    ok(f"{rel}: row count unchanged", n_new == n_old, f"{n_new} rows")
    ok(f"{rel}: all other columns byte-identical", identical)
    ok(f"{rel}: *_siraj_released == original value", released_ok)
    ok(f"{rel}: new eps == Siraj ref/alt contrast (value-matched)", value_ok, f"{n_meas} measured cells, {n_flip} sign changes")
    ok(f"{rel}: cells without measured eps unchanged", untouched_ok)

# linear-probe task2 recomputed independently
LP = ROOT / "pair_haplotype" / "linear_probing" / "siraj"
for m in ["enformer", "borzoi", "alphagenome", "nt", "evo2"]:
    ps = pd.read_csv(LP / m / "pair_summary.tsv", sep="\t")
    orig = pd.read_csv(ARCHIVE / (LP / m / "pair_summary.tsv").relative_to(ROOT), sep="\t")
    u = pd.read_csv(LP / m / "prediction_pair_unique.tsv.gz", sep="\t")
    for row in ps[ps["metric_block"] == "task2_continuous"].itertuples():
        d = u[u["layer"] == row.layer] if "layer" in u.columns else u
        d = d[d["epsilon_exp"].notna()]
        rho = spearmanr(d["epsilon_pred"], d["epsilon_exp"])[0]
        o = orig[(orig["metric_block"] == "task2_continuous") & (orig["layer"] == row.layer)].iloc[0]
        rel_row = ps[(ps["metric_block"] == "task2_continuous_siraj_released_sign") & (ps["layer"] == row.layer)].iloc[0]
        ok(f"LP {m} {row.layer}: task2 recomputed from fixed table", abs(rho - row.spearman) < 1e-12 and len(d) == row.n,
           f"n={len(d)} released {o.spearman:.4f} -> harmonised {row.spearman:.4f}")
        ok(f"LP {m} {row.layer}: released-sign row preserves original", abs(rel_row.spearman - o.spearman) < 1e-12)

# end-to-end: paper's 143 T2 units with the fixed ground-truth table
gt = pd.read_csv(ROOT / "pair_haplotype" / "zero_shot" / "siraj" / "ground_truth" / "siraj_pair_level_table.hg38.tsv", sep="\t", low_memory=False)
g = gt[gt["mpra_epsilon"].notna()][["variant1", "variant2", "mpra_epsilon", "mpra_epsilon_siraj_released", "siraj_recode_sign"]]
pr = pd.read_csv(ROOT / "siraj_replicates" / "results" / "t2_units_predictions.tsv", sep="\t").merge(g, on=["variant1", "variant2"], how="left")
ok("T2 units: all 143 pairs found in fixed ground truth", pr["mpra_epsilon"].notna().all() and pr[["variant1", "variant2"]].drop_duplicates().shape[0] == 143)
ok("T2 units: paper's measured target == released column", np.allclose(pr["measured_epsilon_T2"], pr["mpra_epsilon_siraj_released"], atol=1e-12))
t1 = pd.read_csv(str(_PROJECT_ROOT / "paper_outputs/tables/table1_siraj.tsv"), sep="\t").set_index("metric")
corrected = {}
for (mo, rd), d in pr.groupby(["model", "readout"], sort=False):
    rho_rel = spearmanr(d["mpra_epsilon_siraj_released"], d["prediction"])[0]
    ref = t1.loc["T2 interaction rho", f"{rd}:{mo}"]
    ok(f"T2 {rd}:{mo}: released target reproduces Table 1", abs(rho_rel - ref) < 1e-9, f"{rho_rel:.4f}")
    corrected[(mo, rd)] = spearmanr(d["mpra_epsilon"], d["prediction"])[0]
    a, b = d[d["siraj_recode_sign"] > 0], d[d["siraj_recode_sign"] < 0]
    report.append({"check": f"T2 {rd}:{mo} corrected (fixed ground truth)", "passed": True,
                   "detail": f"released {rho_rel:.3f} -> corrected {corrected[(mo, rd)]:.3f}; "
                             f"vs fixed eps: unflipped {spearmanr(a['mpra_epsilon'], a['prediction'])[0]:.2f}, "
                             f"flipped {spearmanr(b['mpra_epsilon'], b['prediction'])[0]:.2f}"})
nc = pd.read_csv(ROOT / "siraj_replicates" / "t1_t2_previous_vs_corrected.csv")
match = all(abs(corrected[(r.model, r.readout)] - r.T2_corrected) < 1e-9 for r in nc.itertuples())
ok("T2 corrected from fixed files == earlier corrected table (t1_t2_previous_vs_corrected.csv)", match)

# leftovers: any Siraj file with a measured column but no released companion
left = []
for p in list((ROOT / "pair_haplotype").rglob("*siraj*/**/*.ts*")) + list((ROOT / "pair_haplotype").glob("*/siraj/**/*")) + \
         list((ROOT / "context_length_sweep" / "predictions" / "siraj").glob("*/merged/*")):
    if not p.is_file() or not (p.name.endswith(".tsv") or p.name.endswith(".tsv.gz")):
        continue
    with (gzip.open(p, "rt") if p.suffix == ".gz" else open(p)) as fh:
        h = fh.readline().rstrip("\n").split("\t")
    for c in ["mpra_epsilon", "siraj_mpra_epsilon", "epsilon_exp"]:
        if c in h and f"{c}_siraj_released" not in h:
            left.append(f"{p.relative_to(ROOT)}:{c}")
ok("no Siraj share file keeps an un-harmonised measured eps column (shards excluded)", not left, "; ".join(sorted(set(left))))

rep = pd.DataFrame(report)
rep.to_csv(FIX / "verification_report.tsv", sep="\t", index=False)
print(f"\n{int(rep['passed'].sum())}/{len(rep)} checks passed")
