#!/usr/bin/env python3
"""Canonical frozen-representation ridge probe. Model-agnostic.

THIS IS THE SHARED SCRIPT. NT, Evo2, AlphaGenome, Enformer and Borzoi are all evaluated by running
this file unmodified against their own embeddings directory. The only thing that differs between
models is the frozen representation z(s); labels, splits, preprocessing, hyperparameter search and
metrics are identical by construction because they live here.

Because two people running different code would silently bias the cross-model comparison, the
statistical behaviour is pinned explicitly rather than left to library defaults. Every such choice
is listed under "PINNED BEHAVIOUR" below and repeated in README.md, so nobody has to read the source
to know what it does.

PINNED BEHAVIOUR
    Preprocessing   StandardScaler (with_mean=True, with_std=True), fit on OUTER-TRAINING ROWS ONLY.
                    Zero-variance features get scale 1.0 (sklearn's own behaviour, relied on
                    deliberately) so constant dimensions pass through as 0 instead of NaN.
    Estimator       Ridge(fit_intercept=True, solver="cholesky"). The solver is pinned rather than
                    left as "auto": auto dispatches on data shape/sparsity, so two models with
                    different embedding widths could otherwise be fit by different solvers with
                    different numerical behaviour. cholesky is exact and deterministic; with
                    alpha > 0 the system is always well posed.
    Outer CV        5 folds, taken VERBATIM from the frozen split manifest's ``fold`` column.
                    Never recomputed here -- the folds are a frozen protocol artifact.
    Inner CV        5 folds over locus groups within each outer-training set, produced by the same
                    deterministic balanced grouping used to build the outer folds (seed 20260908 +
                    1000 + outer_fold). Group-disjoint by construction.
    Alpha grid      numpy.logspace(-6, 6, 13). Selected on mean inner-fold Spearman; ties broken by
                    lower mean RMSE, then by SMALLER alpha (more regularisation). Endpoint
                    selections are counted and warned about, because an alpha pinned at a boundary
                    means the grid, not the data, chose it.
    Selection data  Alpha is chosen using inner folds only. Outer-test rows are never seen by the
                    scaler, the estimator, or the selection rule.
    Spearman        scipy.stats.spearmanr, i.e. average ranks for ties. Returns NaN when either
                    vector is constant; such folds are reported as NaN, never silently as 0.
    NaN handling    Rows whose embedding is non-finite, or whose label is non-finite, are dropped
                    before fitting and counted in the output. Nothing is imputed.
    Determinism     No randomness anywhere: cholesky is deterministic and fold assignment is
                    hash-based. There is no random_state to set, and results are reproducible
                    without one.
    Siraj           A separate nested CV per cell type. The headline number is the UNWEIGHTED macro
                    average across cell types; pooled variant x cell-type rows are never used for
                    the primary summary, because cell types contribute unequal row counts.

PAIR SCORING -- SCOPE OF THIS FILE
    ``score_haplotypes()`` below is the canonical, unit-tested implementation of the four-haplotype
    contrast, and this run persists every fitted outer-fold probe (coefficients, intercept, scaler
    mean/scale, selected alpha) to ``probe_coefficients.npz`` so a pair run can reload the exact
    frozen probe instead of refitting.

    This file has no pair CLI; pair scoring lives in scripts/run_pair_transfer.py (and
    production/run_pair_transfer.py for the track models). The pair path reuses
    ``score_haplotypes()`` unchanged and selects, for a test pair at locus L, the probe whose
    OUTER-TRAINING set excluded L. The same fitted scaler
    transforms each raw haplotype embedding; no scaler is ever refit on pair data.

Usage
    python3 run_linear_probe.py --dataset siraj --model nt \
        --embedding-dir embeddings/nt/siraj --labels labels/siraj_single_labels.tsv.gz \
        --split-manifest splits/siraj_probe_folds.tsv --pooling mean_local \
        --output-dir single_variant_results
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

from group_folds import balanced_group_folds  # noqa: E402
from io_utils import atomic_json, atomic_npz, atomic_tsv  # noqa: E402

ALPHA_GRID = np.logspace(-6, 6, 13)
N_OUTER = 5
N_INNER = 5
FOLD_SEED = 20260908
RIDGE_SOLVER = "cholesky"

HAPLOTYPES = ("00", "10", "01", "11")
PROTOCOL_FILE = "PROBING_PROTOCOL.yaml"


def stratify_by_cell_type(root: Path, dataset: str) -> bool:
    """Per-dataset stratification policy, READ FROM THE PROTOCOL -- never inferred from the data.

    The previous rule was "stratify whenever cell_type_if_relevant holds more than one value". That
    is correct for Siraj (5 cell types genuinely crossing the same variants) and silently wrong for
    Kircher, whose cell_type is a property of the regulatory element -- each element was assayed in
    one cell line -- so the column does not cross variants at all. Inferring from it shattered
    Kircher's 14 elements into 9 buckets, 5 holding a single group.
    """
    path = Path(root) / PROTOCOL_FILE
    if not path.exists():
        raise SystemExit(
            f"{PROTOCOL_FILE} not found at {path}. Stratification policy is a protocol decision and "
            f"is read from that file; running without it would fall back to inferring from the data, "
            f"which is not allowed. Point --root at the benchmark root.")
    import yaml
    policy = (yaml.safe_load(path.read_text()).get("probe", {})
              .get("stratify_by_cell_type", {}))
    if dataset not in policy:
        raise SystemExit(
            f"{PROTOCOL_FILE} has no probe.stratify_by_cell_type entry for '{dataset}'. Add one "
            f"(true/false) rather than letting the script guess.")
    return bool(policy[dataset])


# --------------------------------------------------------------------------------------
# embedding access
# --------------------------------------------------------------------------------------

class EmbeddingStore:
    """Memory-mapped access to float32 vectors addressed by (embedding_file, embedding_row).

    PERFORMANCE NOTE: ``matrix()`` gathers rows in a Python-level loop. That is fine at Abell and
    Kircher scale (~27-39 k rows) and acceptable for Siraj (~224 k rows per cell type), but it is
    the first place to look if a full Siraj run becomes wall-clock bound. The fix, if needed, is to
    group by ``embedding_file`` and take one vectorised fancy-index per file; it is left simple for
    now because correctness and identical behaviour across all five models matter more here than
    speed, and the gather is not the dominant cost next to 65 ridge fits per stratum.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self._cache: dict[str, np.ndarray] = {}

    def array(self, relative: str) -> np.ndarray:
        if relative not in self._cache:
            path = self.root / relative
            if not path.exists():
                raise FileNotFoundError(f"embedding file missing: {path}")
            self._cache[relative] = np.load(path, mmap_mode="r")
        return self._cache[relative]

    def matrix(self, files: pd.Series, rows: pd.Series) -> np.ndarray:
        out = None
        for i, (f, r) in enumerate(zip(files, rows)):
            vec = np.asarray(self.array(str(f))[int(r)], dtype=np.float64)
            if out is None:
                out = np.empty((len(files), vec.shape[0]), dtype=np.float64)
            elif vec.shape[0] != out.shape[1]:
                raise ValueError(
                    f"inconsistent embedding dimension: {vec.shape[0]} vs {out.shape[1]} "
                    f"(file {f}, row {r})")
            out[i] = vec
        return out if out is not None else np.empty((0, 0))


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------

def safe_spearman(y: np.ndarray, p: np.ndarray) -> float:
    """Average-rank Spearman; NaN (never 0) when a vector is constant or n < 3."""
    if len(y) < 3 or np.all(y == y[0]) or np.all(p == p[0]):
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(spearmanr(y, p).correlation)


def safe_pearson(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 3 or np.all(y == y[0]) or np.all(p == p[0]):
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(pearsonr(y, p)[0])


def direction_accuracy(y: np.ndarray, p: np.ndarray) -> float:
    """Share of rows where predicted and measured effects agree in sign.

    Rows with a measured effect of exactly zero carry no direction and are excluded rather than
    counted as agreement or disagreement.
    """
    mask = y != 0
    if not mask.any():
        return float("nan")
    return float((np.sign(p[mask]) == np.sign(y[mask])).mean())


def r_squared(y: np.ndarray, p: np.ndarray) -> float:
    """Coefficient of determination against the mean of the TEST labels."""
    ss_res = float(((y - p) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(((y - p) ** 2).mean()))


# --------------------------------------------------------------------------------------
# nested CV
# --------------------------------------------------------------------------------------

def inner_folds(groups: np.ndarray, outer_fold: int) -> dict[str, int]:
    sizes = pd.Series(groups).value_counts()
    n = min(N_INNER, len(sizes))
    if n < 2:
        raise ValueError(f"outer fold {outer_fold}: only {len(sizes)} training groups")
    return balanced_group_folds(sizes, n, FOLD_SEED + 1000 + outer_fold)


def select_alpha(x: np.ndarray, y: np.ndarray, groups: np.ndarray,
                 outer_fold: int) -> tuple[float, list[dict]]:
    """Choose alpha on inner folds only. Never sees outer-test rows."""
    assign = inner_folds(groups, outer_fold)
    fold_of = np.array([assign[g] for g in groups])
    trace = []
    for alpha in ALPHA_GRID:
        rhos, errors = [], []
        for k in sorted(set(fold_of)):
            tr, te = fold_of != k, fold_of == k
            if te.sum() < 3 or tr.sum() < 2:
                continue
            scaler = StandardScaler().fit(x[tr])
            model = Ridge(alpha=alpha, fit_intercept=True, solver=RIDGE_SOLVER)
            model.fit(scaler.transform(x[tr]), y[tr])
            pred = model.predict(scaler.transform(x[te]))
            rhos.append(safe_spearman(y[te], pred))
            errors.append(rmse(y[te], pred))
        mean_rho = float(np.nanmean(rhos)) if rhos else float("nan")
        trace.append({"alpha": float(alpha),
                      "mean_inner_spearman": mean_rho,
                      "mean_inner_rmse": float(np.mean(errors)) if errors else float("nan")})
    usable = [t for t in trace if not np.isnan(t["mean_inner_spearman"])]
    if not usable:
        # every inner fold degenerate: fall back to the grid midpoint, warned about explicitly so
        # it is as visible as an endpoint selection rather than silently standing in for a choice
        print(f"  WARNING [outer fold {outer_fold}] every inner fold was degenerate "
              f"(constant labels or too few rows); alpha falls back to 1.0 and was NOT selected "
              f"from data", flush=True)
        return 1.0, trace
    best = max(usable, key=lambda t: (t["mean_inner_spearman"], -t["mean_inner_rmse"], -t["alpha"]))
    return best["alpha"], trace


def run_stratum(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: np.ndarray,
                ids: pd.Series, dataset: str, model: str, stratum: str,
                keep_probes: dict | None = None) -> tuple[list[dict], pd.DataFrame]:
    """Nested CV over the frozen outer folds for one dataset/cell-type stratum."""
    fold_rows, predictions, skipped_folds = [], [], []
    for outer in sorted(set(folds)):
        tr, te = folds != outer, folds == outer
        if te.sum() == 0 or tr.sum() < 10:
            # This used to be a bare `continue`. A stratum holding a SINGLE group hits it on
            # every fold -- the group sits in one fold, so that fold has no training rows and the
            # others have no test rows -- and the stratum vanished with no trace. On Kircher that
            # silently discarded 5 of 9 strata, 7,058 of 34,372 rows.
            skipped_folds.append({"outer_fold": int(outer), "n_train_rows": int(tr.sum()),
                                  "n_test_rows": int(te.sum()),
                                  "reason": "no_test_rows" if te.sum() == 0 else "insufficient_train_rows"})
            continue

        # Second guard: inner-fold alpha selection needs at least TWO training groups. With
        # exactly 2 groups in a stratum the outer fold takes one and leaves one, and inner_folds()
        # raised an uncaught ValueError -- this crashed the track-model runs on Kircher.
        # A fold we cannot honestly fit is skipped and RECORDED, never allowed to abort the run and
        # never dropped silently.
        n_train_groups = len(set(groups[tr]))
        if n_train_groups < 2:
            skipped_folds.append({"outer_fold": int(outer), "n_train_rows": int(tr.sum()),
                                  "n_test_rows": int(te.sum()),
                                  "n_train_groups": n_train_groups,
                                  "reason": "insufficient_train_groups_for_inner_cv"})
            print(f"  WARNING [{stratum} fold {outer}] only {n_train_groups} training group(s): "
                  f"inner-fold alpha selection needs >=2, so this fold is skipped and recorded", flush=True)
            continue
        alpha, trace = select_alpha(x[tr], y[tr], groups[tr], int(outer))

        scaler = StandardScaler().fit(x[tr])
        probe = Ridge(alpha=alpha, fit_intercept=True, solver=RIDGE_SOLVER)
        probe.fit(scaler.transform(x[tr]), y[tr])
        pred = probe.predict(scaler.transform(x[te]))

        at_endpoint = bool(np.isclose(alpha, ALPHA_GRID[0]) or np.isclose(alpha, ALPHA_GRID[-1]))
        if at_endpoint:
            print(f"  WARNING [{stratum} fold {outer}] selected alpha={alpha:g} is at a grid "
                  f"endpoint -- the grid, not the data, may be choosing it", flush=True)

        fold_rows.append({
            "dataset": dataset, "model": model, "cell_type": stratum, "outer_fold": int(outer),
            "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "selected_alpha": float(alpha), "alpha_at_grid_endpoint": at_endpoint,
            "spearman": safe_spearman(y[te], pred), "pearson": safe_pearson(y[te], pred),
            "direction_accuracy": direction_accuracy(y[te], pred),
            "r2": r_squared(y[te], pred), "rmse": rmse(y[te], pred),
            "inner_trace": json.dumps(trace),
        })
        predictions.append(pd.DataFrame({
            "dataset": dataset, "model": model, "cell_type": stratum,
            "outer_fold": int(outer), "variant_id": ids[te].to_numpy(),
            "group_id": groups[te], "y_true": y[te], "y_pred": pred,
        }))
        if keep_probes is not None:
            # retained so pair transfer reuses the probe whose training set excluded this locus
            keep_probes[(stratum, int(outer))] = {
                "scaler": scaler, "probe": probe, "alpha": float(alpha)}

    if not fold_rows:
        n_groups = len(set(groups))
        print(f"  WARNING [{stratum}] produced ZERO usable folds and is DROPPED from the results: "
              f"{len(ids)} rows, {n_groups} group(s) across {len(set(folds))} fold(s). "
              f"A stratum needs groups in at least two folds to train and test. "
              f"This is recorded in dropped_strata, never skipped silently.", flush=True)
    out = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    return fold_rows, out, {"stratum": stratum, "n_rows": int(len(ids)),
                            "n_groups": int(len(set(groups))),
                            "n_folds_present": int(len(set(folds))),
                            "skipped_folds": skipped_folds,
                            "produced_results": bool(fold_rows)}


# --------------------------------------------------------------------------------------
# pair-haplotype scoring (Parts 8-13) -- canonical, so nothing downstream reimplements it
# --------------------------------------------------------------------------------------

def score_haplotypes(scaler: StandardScaler, probe: Ridge, z00: np.ndarray, z10: np.ndarray,
                     z01: np.ndarray, z11: np.ndarray) -> dict[str, np.ndarray]:
    """Apply an already-fitted scaler and probe to four raw haplotype embeddings.

    The scaler is the one fitted on the outer-TRAINING singles. It is never refit on pair data:
    doing so would let pair-set statistics into a probe that is supposed to be frozen.

    With f(z) = w.((z - mu) / sigma) + b, both nuisance terms vanish from the interaction contrast
    because their coefficients sum to zero (+1 -1 -1 +1):

        epsilon_pred = f(z11) - f(z10) - f(z01) + f(z00) = w.((z11 - z10 - z01 + z00) / sigma)

    so epsilon_pred is free of both the intercept and the centring vector. joint_hat and
    additive_hat are tracked as first-class quantities rather than derived later, because their
    difference is the decisive test of whether the probe learned anything beyond summing marginals.
    """
    for name, z in (("z00", z00), ("z10", z10), ("z01", z01), ("z11", z11)):
        if z.shape != z00.shape:
            raise ValueError(f"haplotype {name} shape {z.shape} != z00 shape {z00.shape}")

    f00, f10 = probe.predict(scaler.transform(z00)), probe.predict(scaler.transform(z10))
    f01, f11 = probe.predict(scaler.transform(z01)), probe.predict(scaler.transform(z11))

    epsilon_pred = f11 - f10 - f01 + f00
    joint_hat = f11 - f00

    # NOTE -- deviation from the literal formula in the original specification, which writes
    #     additive_hat_AB = f(z10) + f(z01) - f(z00)      [= yhat_A + yhat_B - beta0]
    # That literal form does NOT satisfy the identity the same specification requires twice, namely
    # joint_hat_AB - additive_hat_AB == epsilon_pred: it misses by exactly f(z00), which still
    # carries the intercept b and the centring term -- the very quantities the contrast exists to
    # cancel. Everything in "effect relative to the reference haplotype" space resolves it:
    #     yhat_A = f(z10) - f(z00),  yhat_B = f(z01) - f(z00)
    #     additive_hat = yhat_A + yhat_B = f(z10) + f(z01) - 2 f(z00)
    # which is also the specification's own intent ("one duplicate intercept removed"), and gives
    #     joint_hat - additive_hat = f11 - f10 - f01 + f00 = epsilon_pred   exactly.
    # The required identity is the binding constraint, so it wins over the literal expression.
    # Enforced by test_run_linear_probe.py.
    additive_hat = f10 + f01 - 2.0 * f00

    return {"f00": f00, "f10": f10, "f01": f01, "f11": f11,
            "epsilon_pred": epsilon_pred, "joint_hat_AB": joint_hat,
            "additive_hat_AB": additive_hat}


# --------------------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------------------

def load_inputs(args) -> pd.DataFrame:
    meta = pd.read_csv(Path(args.embedding_dir) / "single_variant_metadata.tsv.gz",
                       sep="\t", low_memory=False)
    required = {"variant_id", "group_id", "fold", "experimental_effect", "qc_pass",
                "embedding_file", "embedding_row"}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"embedding metadata missing columns: {sorted(missing)}")

    splits = pd.read_csv(args.split_manifest, sep="\t", low_memory=False)
    known = set(splits.variant_id)
    unknown = set(meta.variant_id) - known
    if unknown:
        raise ValueError(
            f"{len(unknown)} embedded variants are absent from the frozen split manifest "
            f"(e.g. {sorted(unknown)[:3]}). Folds are frozen and must not be invented here.")

    # the frozen split manifest is authoritative for group and fold, not the embedding metadata
    meta = meta.drop(columns=[c for c in ("group_id", "fold") if c in meta.columns])
    meta = meta.merge(splits[["variant_id", "locus_group", "fold"]], on="variant_id", how="left")
    meta = meta.rename(columns={"locus_group": "group_id"})
    return meta


def summarize(fold_rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(fold_rows)
    if frame.empty:
        return frame
    metrics = ["spearman", "pearson", "direction_accuracy", "r2", "rmse"]
    per_cell = (frame.groupby(["dataset", "model", "cell_type"])
                .agg(n_folds=("outer_fold", "size"), n_test=("n_test", "sum"),
                     **{m: (m, "mean") for m in metrics})
                .reset_index())
    per_cell["scope"] = "per_cell_type"
    # unweighted macro average: each cell type counts once regardless of its row count
    macro = (per_cell.groupby(["dataset", "model"])[metrics].mean().reset_index())
    macro["scope"] = "macro_average_unweighted"
    macro["n_folds"] = int(per_cell.n_folds.sum())
    macro["n_test"] = int(per_cell.n_test.sum())
    macro["cell_type"] = "ALL"
    return pd.concat([per_cell, macro], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--embedding-dir", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--pooling", default="mean_local")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]),
                        help=f"benchmark root holding {PROTOCOL_FILE}; defaults to this script's "
                             f"parent package, so existing invocations need no change")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.root).resolve()
    meta = load_inputs(args)
    store = EmbeddingStore(Path(args.embedding_dir))

    usable = meta.loc[meta.qc_pass.astype(str).str.lower().isin({"true", "1"})
                      & meta.experimental_effect.notna()].copy()
    dropped_qc = int(len(meta) - len(usable))

    x = store.matrix(usable.embedding_file, usable.embedding_row)
    finite = np.isfinite(x).all(axis=1) & np.isfinite(usable.experimental_effect.to_numpy())
    dropped_nonfinite = int((~finite).sum())
    usable, x = usable.loc[finite].reset_index(drop=True), x[finite]

    y = usable.experimental_effect.to_numpy(dtype=np.float64)
    groups = usable.group_id.to_numpy()
    folds = usable.fold.to_numpy()

    print(f"{args.dataset}/{args.model}: {len(usable)} rows, dim {x.shape[1]}, "
          f"dropped {dropped_qc} (qc/label) + {dropped_nonfinite} (non-finite)", flush=True)

    stratify = stratify_by_cell_type(root, args.dataset)
    if stratify:
        if ("cell_type_if_relevant" not in usable.columns
                or not usable.cell_type_if_relevant.notna().any()):
            raise SystemExit(
                f"{PROTOCOL_FILE} says stratify {args.dataset} by cell type, but "
                f"cell_type_if_relevant is absent/empty in the embedding metadata.")
        strata = sorted(usable.cell_type_if_relevant.dropna().unique())
    else:
        # one unified stratum: the dataset's own group_id/fold already encode the intended CV
        strata = [None]
    print(f"  stratification: {'per cell type' if stratify else 'single stratum'} "
          f"({len(strata)} stratum/strata), per {PROTOCOL_FILE}", flush=True)

    all_folds, all_preds, probes, stratum_reports = [], [], {}, []
    for stratum in strata:
        if stratum is None:
            mask = np.ones(len(usable), dtype=bool)
            name = "ALL"
        else:
            mask = (usable.cell_type_if_relevant == stratum).to_numpy()
            name = str(stratum)
        print(f"  stratum {name}: {int(mask.sum())} rows", flush=True)
        rows, preds, report = run_stratum(x[mask], y[mask], groups[mask], folds[mask],
                                          usable.variant_id[mask].reset_index(drop=True),
                                          args.dataset, args.model, name, keep_probes=probes)
        stratum_reports.append(report)
        all_folds += rows
        if not preds.empty:
            all_preds.append(preds)

    # Persist every fitted outer-fold probe so Step 10's pair scoring reloads the exact frozen
    # probe rather than refitting one. Also lets the frozen-probe gate hash coefficients before
    # any pair label is ever opened.
    if probes:
        payload: dict[str, np.ndarray] = {}
        index = []
        for (stratum, outer), fit in sorted(probes.items()):
            key = f"{stratum}|{outer}"
            payload[f"{key}|coef"] = fit["probe"].coef_.astype(np.float64)
            payload[f"{key}|intercept"] = np.array([fit["probe"].intercept_], dtype=np.float64)
            payload[f"{key}|scaler_mean"] = fit["scaler"].mean_.astype(np.float64)
            payload[f"{key}|scaler_scale"] = fit["scaler"].scale_.astype(np.float64)
            index.append({"cell_type": stratum, "outer_fold": outer, "alpha": fit["alpha"],
                          "key": key, "dim": int(fit["probe"].coef_.shape[0])})
        atomic_npz(payload, out_dir / f"probe_coefficients_{args.dataset}_{args.model}.npz")
        atomic_tsv(pd.DataFrame(index),
                   out_dir / f"probe_coefficient_index_{args.dataset}_{args.model}.tsv")

    fold_frame = pd.DataFrame(all_folds)
    atomic_tsv(fold_frame, out_dir / "probe_fold_results.tsv")
    if all_preds:
        atomic_tsv(pd.concat(all_preds, ignore_index=True),
                   out_dir / "probe_predictions.tsv.gz")
    atomic_tsv(summarize(all_folds), out_dir / "probe_summary.tsv")
    dropped = [r for r in stratum_reports if not r["produced_results"]]
    if dropped:
        rows_lost = sum(r["n_rows"] for r in dropped)
        print(f"\n  *** {len(dropped)} of {len(stratum_reports)} strata produced NO results: "
              f"{[r['stratum'] for r in dropped]} -- {rows_lost} rows "
              f"({100*rows_lost/max(1,len(usable)):.1f}% of this dataset) are ABSENT from every "
              f"metric below, including the macro average. ***", flush=True)

    atomic_json({
        "dataset": args.dataset, "model": args.model, "pooling": args.pooling,
        "stratification_by_cell_type": stratify,
        "strata_total": len(stratum_reports),
        "strata_with_results": len(stratum_reports) - len(dropped),
        "dropped_strata": dropped,
        "rows_in_dropped_strata": sum(r["n_rows"] for r in dropped),
        "n_rows_used": int(len(usable)), "embedding_dim": int(x.shape[1]),
        "dropped_qc_or_missing_label": dropped_qc, "dropped_non_finite": dropped_nonfinite,
        "alpha_grid": [float(a) for a in ALPHA_GRID], "ridge_solver": RIDGE_SOLVER,
        "n_outer_folds": N_OUTER, "n_inner_folds": N_INNER,
        "alpha_at_endpoint_folds": int(fold_frame.alpha_at_grid_endpoint.sum())
        if not fold_frame.empty else 0,
    }, out_dir / f"probe_runinfo_{args.dataset}_{args.model}.json")
    print(f"wrote results to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
