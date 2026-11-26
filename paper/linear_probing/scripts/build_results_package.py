#!/usr/bin/env python3
"""Assemble a results package for ONE model in a fixed layout.

Every model (NT, Evo2, AlphaGenome, Enformer, Borzoi) is packaged into an identically-shaped bundle,
so packages can be regenerated and diffed.

    <OUT>/
      RESULTS.md                     human summary, generated
      CHECKSUMS.sha256               every file in the package
      PROBING_PROTOCOL.yaml          the protocol these numbers were computed under
      csv/                           the 4 flat metric tables -- this is what gets read/plotted
        task1_single_variant_metrics.csv
        task2_pair_continuous_metrics.csv
        task3_pair_detection_metrics.csv
        additive_baseline_metrics.csv
      predictions/
        single_variant/<dataset>/probe_predictions_<model>_<dataset>_<layer>.tsv.gz
        pairs/pair_predictions_<model>_<dataset>.tsv.gz
      metrics_raw/
        single_variant/<dataset>/<layer>/{probe_summary.tsv,probe_fold_results.tsv,runinfo.json}
        pairs/pair_metrics_<model>_<dataset>.tsv

CSV column order is taken from the NT package verbatim so the two are concatenable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

T1_COLS = ["model", "dataset", "layer", "scope", "cell_type", "n_folds", "n_test",
           "spearman", "pearson", "direction_accuracy", "r2", "rmse"]
T2_COLS = ["model", "dataset", "layer", "protocol", "n", "spearman", "pearson"]
T3_COLS = ["model", "dataset", "layer", "protocol", "n", "n_positive", "positive_rate",
           "auroc", "auprc"]
AB_COLS = ["model", "dataset", "layer", "protocol", "n", "corr_joint_vs_additive",
           "mean_abs_epsilon_pred", "mean_abs_joint_hat", "epsilon_share_of_joint"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--datasets", nargs="*", default=["abell", "kircher", "siraj"])
    ap.add_argument("--pair-datasets", nargs="*", default=["abell", "siraj"])
    ap.add_argument("--out", required=True, help="output directory name under results_package/")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    sweep = root / "single_variant_results/secondary_layer_sweep" / args.model
    ptx = root / "pair_transfer_results"
    out = root / "results_package" / args.out
    if out.exists():
        shutil.rmtree(out)
    for sub in ("csv", "predictions/pairs", "metrics_raw/pairs"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    t1 = []
    missing = []
    for ds in args.datasets:
        dsdir = sweep / ds
        if not dsdir.exists():
            missing.append(f"{args.model}/{ds}: no sweep directory"); continue
        (out / f"predictions/single_variant/{ds}").mkdir(parents=True, exist_ok=True)
        for ld in sorted(p for p in dsdir.iterdir() if p.is_dir()):
            layer = ld.name
            summ = ld / "probe_summary.tsv"
            if not summ.exists():
                missing.append(f"{args.model}/{ds}/{layer}: no probe_summary.tsv"); continue
            s = pd.read_csv(summ, sep="\t")
            s.insert(0, "layer", layer)
            for c in ("model", "dataset"):
                if c not in s.columns:
                    s[c] = args.model if c == "model" else ds
            t1.append(s)
            # predictions, renamed so the filename alone identifies model/dataset/layer
            pred = ld / "probe_predictions.tsv.gz"
            if pred.exists():
                shutil.copy2(pred, out / f"predictions/single_variant/{ds}/"
                                        f"probe_predictions_{args.model}_{ds}_{layer}.tsv.gz")
            else:
                missing.append(f"{args.model}/{ds}/{layer}: no probe_predictions.tsv.gz")
            raw = out / f"metrics_raw/single_variant/{ds}/{layer}"
            raw.mkdir(parents=True, exist_ok=True)
            for name in ("probe_summary.tsv", "probe_fold_results.tsv"):
                if (ld / name).exists():
                    shutil.copy2(ld / name, raw / name)
            for j in ld.glob("probe_runinfo_*.json"):
                shutil.copy2(j, raw / j.name)

    if t1:
        f = pd.concat(t1, ignore_index=True)
        for c in T1_COLS:
            if c not in f.columns:
                f[c] = pd.NA
        f[T1_COLS].to_csv(out / "csv/task1_single_variant_metrics.csv", index=False)

    t2, t3, ab = [], [], []
    for ds in args.pair_datasets:
        m = ptx / f"pair_metrics_{args.model}_{ds}.tsv"
        if not m.exists():
            missing.append(f"{args.model}/{ds}: no pair_metrics"); continue
        d = pd.read_csv(m, sep="\t")
        t2.append(d[d.metric_block == "T2_continuous"])
        t3.append(d[d.metric_block == "T3_detection"])
        ab.append(d[d.metric_block == "additive_baseline"])
        shutil.copy2(m, out / f"metrics_raw/pairs/{m.name}")
        p = ptx / f"pair_predictions_{args.model}_{ds}.tsv.gz"
        if p.exists():
            shutil.copy2(p, out / f"predictions/pairs/{p.name}")
        else:
            missing.append(f"{args.model}/{ds}: no pair_predictions")

    for frames, cols, name in ((t2, T2_COLS, "task2_pair_continuous_metrics.csv"),
                               (t3, T3_COLS, "task3_pair_detection_metrics.csv"),
                               (ab, AB_COLS, "additive_baseline_metrics.csv")):
        if frames:
            f = pd.concat(frames, ignore_index=True)
            for c in cols:
                if c not in f.columns:
                    f[c] = pd.NA
            f[cols].sort_values(["dataset", "layer"]).to_csv(out / f"csv/{name}", index=False)

    shutil.copy2(root / "PROBING_PROTOCOL.yaml", out / "PROBING_PROTOCOL.yaml")

    files = sorted(p for p in out.rglob("*") if p.is_file())
    with open(out / "CHECKSUMS.sha256", "w") as fh:
        for p in files:
            fh.write(f"{sha256(p)}  {p.relative_to(out)}\n")

    print(f"package: {out.relative_to(root)}")
    print(f"  files: {len(files) + 1}   size: {sum(p.stat().st_size for p in files) / 1e6:.0f} MB")
    for name in sorted((out / 'csv').glob('*.csv')):
        print(f"  {name.name}: {sum(1 for _ in open(name)) - 1} rows")
    if missing:
        print(f"  MISSING ({len(missing)}):")
        for m in missing:
            print(f"    - {m}")
        sys.exit(1)
    print("  no missing inputs")


if __name__ == "__main__":
    main()
