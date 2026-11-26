#!/usr/bin/env python3
"""SECONDARY layer sweep: run the shared probe once per layer and collect a comparison table.

WHAT THIS IS, AND IS NOT
    This is the SECONDARY diagnostic the protocol already provides for
    ("fixed-by-inspection as PRIMARY, plus a labelled SECONDARY sweep"). It is compliant with the
    current design no matter how Decision 1 resolves, precisely because it anoints nothing: every
    output row carries analysis_tier = "SECONDARY_LAYER_SWEEP", and no layer is marked primary.

    Choosing the primary layer is a separate, pre-specified decision, not this script's. What this produces
    is the empirical evidence that was previously lacking -- there was only the architectural
    argument (Evo2's mixed attention/convolution stack).

    The probe is invoked UNMODIFIED, once per layer directory, exactly as any external user
    would invoke it. Nothing here reaches inside run_linear_probe.py.

Outputs
    single_variant_results/secondary_layer_sweep/<model>/<dataset>/<layer>/   per-run probe output
    single_variant_results/secondary_layer_sweep/layer_sweep_summary.tsv      the comparison table
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))

from io_utils import atomic_tsv  # noqa: E402
from path_safety import PROJECT_ROOT  # noqa: E402

TIER = "SECONDARY_LAYER_SWEEP"

# The sweep is GATED on the capture-aliasing verdict, enforced here rather than remembered.
# Two ways running early would silently corrupt the very table this sweep exists to produce:
#   1. Evo2's `norm` is known to duplicate `blocks.31` byte-for-byte. Probing it would add a
#      relabelled copy of blocks.31 as a sixth "layer", inflating the comparison with a duplicate --
#      precisely the confusion the layer-selection decision needs to avoid.
#   2. If cloning changes values on layers beyond that pair, the affected model's embeddings are
#      unverified. Every CV number computed from them would be discarded along with the embeddings,
#      throwing away analysis work on top of extraction work.
VERDICT_FILE = "qc/capture_aliasing_verdict.json"


def require_verdict(root: Path, models: list[str]) -> dict:
    path = root / VERDICT_FILE
    if not path.exists():
        raise SystemExit(
            f"REFUSING TO RUN: {VERDICT_FILE} does not exist.\n"
            "The capture-aliasing diagnostics (detach() vs detach().clone(), all layers, both "
            "models) have not returned a verdict. Until they do, no embedding directory is known "
            "to be trustworthy. See qc/pre_clone_fix_extraction_inventory.json for the decision "
            "rule, and run scripts/record_aliasing_verdict.py once both jobs finish.")
    verdict = json.loads(path.read_text())
    blocked = [m for m in models if verdict.get("models", {}).get(m, {}).get("cleared") is not True]
    if blocked:
        raise SystemExit(
            f"REFUSING TO RUN: these models are not cleared by {VERDICT_FILE}: {blocked}\n"
            f"status: {json.dumps(verdict.get('models', {}), indent=2)}")
    return verdict


def excluded_layers(verdict: dict, model: str) -> set:
    """Layers the verdict marks as duplicates or unverified -- never probed as distinct points."""
    return set(verdict.get("models", {}).get(model, {}).get("excluded_layers", []))


def labels_file(root: Path, dataset: str) -> Path:
    """Read the labels path from PROBING_PROTOCOL.yaml -- never reconstruct it from the name.

    This used to be `labels/{dataset}_single_labels.tsv.gz`, which silently kept pointing at the
    deprecated v1.0.0 Abell file after v1.0.2 replaced it. The protocol is the single place that
    names which label file is canonical, as it is for the stratification policy. Fails closed rather than guessing.
    """
    import yaml
    spec = yaml.safe_load((root / "PROBING_PROTOCOL.yaml").read_text())
    entry = (spec.get("labels") or {}).get(dataset)
    if not entry or "file" not in entry:
        raise SystemExit(f"PROBING_PROTOCOL.yaml has no labels.{dataset}.file entry; refusing to "
                         f"guess a label path for '{dataset}'")
    path = root / entry["file"]
    if not path.exists():
        raise SystemExit(f"labels.{dataset}.file names {entry['file']}, which does not exist")
    return path


def run_one(root: Path, model: str, dataset: str, layer_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    proc = subprocess.run(
        [sys.executable, str(HERE / "run_linear_probe.py"),
         "--dataset", dataset, "--model", model,
         "--embedding-dir", str(layer_dir),
         "--labels", str(labels_file(root, dataset)),
         "--split-manifest", str(root / f"splits/{dataset}_probe_folds.tsv"),
         "--pooling", "mean_local", "--output-dir", str(out_dir)],
        capture_output=True, text=True)
    elapsed = time.time() - started
    if proc.returncode != 0:
        return {"status": "FAILED", "error": proc.stderr.strip()[-300:], "seconds": elapsed}
    return {"status": "OK", "seconds": elapsed,
            "endpoint_alpha_warnings": proc.stdout.count("at a grid endpoint")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", default=["nt", "evo2"])
    parser.add_argument("--datasets", nargs="*", default=["siraj", "abell", "kircher"])
    parser.add_argument("--layers", nargs="*", default=[],
                        help="restrict to these layer names (for Slurm array parallelism)")
    parser.add_argument("--aggregate-only", action="store_true",
                        help="rebuild the summary table from probe output already on disk, "
                             "without re-running any probe")
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    args = parser.parse_args()

    root = Path(args.root).resolve()
    verdict = require_verdict(root, args.models)
    print(f"aliasing verdict: {verdict.get('summary', '(no summary)')}\n", flush=True)
    sweep_root = root / "single_variant_results/secondary_layer_sweep"
    rows = []

    for model in args.models:
        for dataset in args.datasets:
            base = root / f"embeddings/{model}/{dataset}/by_layer"
            if not base.exists():
                print(f"[skip] {model}/{dataset}: no embeddings", flush=True)
                continue
            for layer_dir in sorted(p for p in base.iterdir() if p.is_dir()):
                layer = layer_dir.name
                if layer in excluded_layers(verdict, model):
                    print(f"[skip] {model}/{dataset}/{layer}: excluded by the aliasing verdict "
                          f"(duplicate or unverified) -- not a distinct sweep point", flush=True)
                    continue
                if args.layers and layer not in args.layers:
                    continue
                if not (layer_dir / "single_variant_metadata.tsv.gz").exists():
                    print(f"[skip] {model}/{dataset}/{layer}: metadata not assembled", flush=True)
                    continue
                out_dir = sweep_root / model / dataset / layer
                if args.aggregate_only:
                    if not (out_dir / "probe_summary.tsv").exists():
                        continue
                    result = {"status": "OK", "seconds": 0.0, "endpoint_alpha_warnings": 0}
                else:
                    print(f"[run ] {model}/{dataset}/{layer} ...", flush=True)
                    result = run_one(root, model, dataset, layer_dir, out_dir)
                if result["status"] != "OK":
                    print(f"       FAILED: {result['error']}", flush=True)
                    rows.append({"analysis_tier": TIER, "model": model, "dataset": dataset,
                                 "layer": layer, "status": "FAILED"})
                    continue

                summary = pd.read_csv(out_dir / "probe_summary.tsv", sep="\t")
                for _, r in summary.iterrows():
                    rows.append({
                        "analysis_tier": TIER,
                        "model": model, "dataset": dataset, "layer": layer,
                        "scope": r.get("scope"), "cell_type": r.get("cell_type"),
                        "n_folds": r.get("n_folds"), "n_test": r.get("n_test"),
                        "spearman": r.get("spearman"), "pearson": r.get("pearson"),
                        "direction_accuracy": r.get("direction_accuracy"),
                        "r2": r.get("r2"), "rmse": r.get("rmse"),
                        "seconds": round(result["seconds"], 1),
                        "endpoint_alpha_warnings": result["endpoint_alpha_warnings"],
                        "primary_layer": "not designated at run time (see predictions/glm_probe_layers.tsv)",
                    })
                macro = summary.loc[summary.scope == "macro_average_unweighted"]
                rho = float(macro.spearman.iloc[0]) if len(macro) else float("nan")
                print(f"       macro Spearman {rho:+.4f}  ({result['seconds']:.0f}s)", flush=True)

    if not rows:
        raise SystemExit("no sweep results produced")
    frame = pd.DataFrame(rows)
    atomic_tsv(frame, sweep_root / "layer_sweep_summary.tsv")
    print(f"\nwrote {len(frame)} rows to "
          f"{(sweep_root / 'layer_sweep_summary.tsv').relative_to(root)}", flush=True)

    macro = frame.loc[frame.scope == "macro_average_unweighted"]
    if not macro.empty:
        print("\nmacro-average Spearman by layer (SECONDARY sweep; no layer is primary):")
        pivot = macro.pivot_table(index=["model", "layer"], columns="dataset",
                                  values="spearman", aggfunc="first")
        print(pivot.to_string())


if __name__ == "__main__":
    main()
