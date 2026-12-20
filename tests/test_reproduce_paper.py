"""Every Table 1 / Table A2 cell (T1-T3, all models, both readouts, 1/distance) must be
reproduced from the released task tables and baseline predictions.

Run with `pytest tests/` or `python tests/test_reproduce_paper.py`. Siraj T1 rows need the
external Siraj single-variant prediction file (see predictions/README.md), and Abell rows need
the Abell tables rebuilt by `python scripts/rebuild_abell.py`; missing inputs are skipped.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epistasis_bench import data as D  # noqa: E402
from epistasis_bench.cli import baseline_rows  # noqa: E402

KEY = ["dataset", "predictor", "readout", "task", "subset", "metric"]
TOL = 1e-6  # observed max |diff| 1.7e-7 (near-tied scores; floating-point summation order)


def compare() -> pd.DataFrame:
    expected = pd.read_csv(ROOT / "results" / "paper_table_a2.tsv", sep="\t")
    have_siraj_t1 = (D.predictions_dir() / "siraj_single_variant.tsv.gz").exists()
    if not D.abell_available():  # Abell values are rebuilt locally by scripts/rebuild_abell.py
        expected = expected[expected.dataset != "abell"]
    rows = []
    for ds in ["abell", "kircher", "siraj"]:
        if ds == "abell" and not D.abell_available():
            continue
        if ds == "siraj" and not have_siraj_t1:
            from epistasis_bench.evaluate import evaluate_distance_baseline, evaluate_pairs
            task, pred = D.load_pairs(ds), D.load_baseline_predictions(ds, "pairs")
            for m in D.MODELS:
                for r in D.READOUTS:
                    t3 = f"{m}_{r}_t3"
                    rows += [{"predictor": m, "readout": r, **x} for x in evaluate_pairs(
                        task, pred[f"{m}_{r}"], ds, pred_t3=pred[t3] if t3 in pred.columns else None)]
            for r in D.READOUTS:
                rows += [{"predictor": "inverse_distance", "readout": r, **x} for x in evaluate_distance_baseline(task, ds, r)]
            expected = expected[~((expected.dataset == "siraj") & (expected.task == "T1"))]
        else:
            rows += baseline_rows([ds])
    got = pd.DataFrame(rows)
    m = expected.merge(got[KEY + ["value"]], on=KEY, how="left", suffixes=("_paper", "_bench"))
    m["abs_diff"] = (m["value_paper"] - m["value_bench"]).abs()
    return m


T4_PAPER = {  # Table 1, T4 rows (unrounded values behind the printed table)
    "enformer": (-0.0019142287843529, 47.333333333333336), "borzoi": (0.00187257665840585, 53.666666666666664),
    "alphagenome": (0.00075367833301435, 51.66666666666667), "nt": (0.00012516090362059998, 51.0),
    "evo2": (-0.0013674431147615998, 48.66666666666667)}


def test_t4_summary():
    s = pd.read_csv(D.predictions_dir() / "geuvadis_t4_gene_summary.tsv", sep="\t")
    genes = set(pd.read_csv(D.data_dir() / "geuvadis_t4_genes.tsv", sep="\t")["gene_id"])
    assert set(s["gene_id"]) == genes and len(genes) == 300
    for m, (med, pct) in T4_PAPER.items():
        d = s.loc[s["model"] == m, "delta_rho"]
        assert len(d) == 300 and abs(d.median() - med) <= TOL and abs((d > 0).mean() * 100 - pct) <= TOL, m


def test_reproduce_paper_tables():
    m = compare()
    bad = m[~(m["abs_diff"] <= TOL)]
    assert bad.empty, bad.to_string()


if __name__ == "__main__":
    m = compare()
    with pd.option_context("display.float_format", "{:.3e}".format):
        print(m.to_string(index=False))
    test_t4_summary()
    print("T4 (Table 1): reproduced")
    n_bad = int((~(m["abs_diff"] <= TOL)).sum())
    print(f"\n{len(m) - n_bad}/{len(m)} paper values reproduced (|diff| <= {TOL})")
    sys.exit(1 if n_bad else 0)
