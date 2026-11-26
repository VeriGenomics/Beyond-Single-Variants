"""Command-line interface: `epistasis-bench evaluate` and `epistasis-bench baselines`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import data as D
from .evaluate import evaluate_distance_baseline, evaluate_pairs, evaluate_single_variant


def _write(rows: list[dict], out: Path | None) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, sep="\t", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.round(4).to_string(index=False))
    return df


def cmd_evaluate(a) -> None:
    pred = pd.read_csv(a.predictions, sep=None, engine="python")
    rows = []
    if a.task == "t1":
        task = D.load_single_variant(a.dataset)
        p = D.align_single_variant(task, pred, a.column)
        rows += evaluate_single_variant(task, p, a.dataset, a.bootstrap, a.seed)
    else:
        task = D.load_pairs(a.dataset)
        p = D.align_pairs(task, pred, a.column)
        p3 = D.align_pairs(task, pred, a.t3_column) if a.t3_column else None
        rows += evaluate_pairs(task, p, a.dataset, a.bootstrap, a.seed, pred_t3=p3)
    for r in rows:
        r["predictor"] = a.name
    _write(rows, a.out)


def baseline_rows(datasets, n_boot: int = 0, seed: int = 0) -> list[dict]:
    rows = []
    for ds in datasets:
        if ds == "abell" and not D.abell_available():
            print("[skip] abell: task tables not built; run: python scripts/rebuild_abell.py", file=sys.stderr)
            continue
        sv_file = D.predictions_dir() / f"{ds}_single_variant.tsv.gz"
        if not sv_file.exists():
            print(f"[skip] {ds} T1: {sv_file} not found (distributed separately; see predictions/README.md)",
                  file=sys.stderr)
        else:
            task = D.load_single_variant(ds)
            pred = D.load_baseline_predictions(ds, "single_variant")
            _check_aligned(task, pred, ["variant_key"] + (["cell_type"] if ds != "kircher" else ["element"]))
            for m in D.MODELS:
                for r in D.READOUTS:
                    for row in evaluate_single_variant(task, pred[f"{m}_{r}"], ds, n_boot, seed):
                        rows.append({"predictor": m, "readout": r, **row})
        if ds not in D.DATASETS_PAIR:
            continue
        task = D.load_pairs(ds)
        pred = D.load_baseline_predictions(ds, "pairs")
        _check_aligned(task, pred, ["variant1", "variant2", "cell_type"])
        for m in D.MODELS:
            for r in D.READOUTS:
                t3 = f"{m}_{r}_t3"  # zero-shot track models: separate T3 detection score
                for row in evaluate_pairs(task, pred[f"{m}_{r}"], ds, n_boot, seed,
                                          pred_t3=pred[t3] if t3 in pred.columns else None):
                    rows.append({"predictor": m, "readout": r, **row})
        for r in D.READOUTS:
            for row in evaluate_distance_baseline(task, ds, r, n_boot, seed):
                rows.append({"predictor": "inverse_distance", "readout": r, **row})
    return rows


def _check_aligned(task, pred, keys) -> None:
    if len(task) != len(pred) or not task[keys].reset_index(drop=True).equals(pred[keys].reset_index(drop=True)):
        raise ValueError("baseline predictions are not row-aligned with the task table")


def cmd_baselines(a) -> None:
    _write(baseline_rows(a.datasets, a.bootstrap, a.seed), a.out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="epistasis-bench", description="Regulatory-epistasis benchmark evaluation")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("evaluate", help="score your own predictions on one task")
    e.add_argument("--task", choices=["t1", "pairs"], required=True,
                   help="t1 = single-variant regression; pairs = T2 interaction regression + T3 detection")
    e.add_argument("--dataset", required=True, choices=sorted(set(D.DATASETS_SINGLE)))
    e.add_argument("--predictions", type=Path, required=True, help="TSV/CSV of predictions (see README)")
    e.add_argument("--column", default="prediction", help="prediction column name (default: prediction)")
    e.add_argument("--t3-column", default=None,
                   help="optional separate column for T3 detection (default: same as --column)")
    e.add_argument("--name", default="my_model", help="label for the predictor in the output")
    e.add_argument("--bootstrap", type=int, default=0, help="locus-cluster bootstrap resamples for 95%% CIs (paper: 2000)")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", type=Path)
    e.set_defaults(func=cmd_evaluate)

    b = sub.add_parser("baselines", help="score the five released models (zero-shot and linear probe) + 1/distance")
    b.add_argument("--datasets", nargs="+", default=list(D.DATASETS_SINGLE), choices=list(D.DATASETS_SINGLE))
    b.add_argument("--bootstrap", type=int, default=0)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", type=Path)
    b.set_defaults(func=cmd_baselines)

    a = ap.parse_args(argv)
    if a.cmd == "evaluate" and a.task == "pairs" and a.dataset not in D.DATASETS_PAIR:
        sys.exit(f"pair tasks are defined for {D.DATASETS_PAIR} only")
    a.func(a)


if __name__ == "__main__":
    main()
