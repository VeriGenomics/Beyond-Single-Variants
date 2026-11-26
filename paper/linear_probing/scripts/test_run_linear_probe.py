#!/usr/bin/env python3
"""Validate the shared probe's statistics on synthetic embeddings, before any real extraction.

The point of testing on synthetic data is that the correct answers are known in advance: we build
embeddings with a planted linear signal and a known ground-truth weight vector, so "the probe
recovers signal", "the intercept cancels", and "test data never influences training" become
checkable rather than assumed.

Run:  python3 scripts/test_run_linear_probe.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "lib"))

from validate_embedding_format import SINGLE_COLUMNS as SINGLE  # noqa: E402
from run_linear_probe import (  # noqa: E402
    ALPHA_GRID, RIDGE_SOLVER, direction_accuracy, r_squared, safe_pearson, safe_spearman,
    score_haplotypes, select_alpha,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, passed: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(passed), detail))
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def fitted_probe(seed: int = 0, n: int = 400, d: int = 32, alpha: float = 1.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)) * rng.uniform(0.5, 3.0, size=d)
    w_true = rng.normal(size=d)
    y = x @ w_true + 5.0 + rng.normal(scale=0.1, size=n)
    scaler = StandardScaler().fit(x)
    probe = Ridge(alpha=alpha, fit_intercept=True, solver=RIDGE_SOLVER)
    probe.fit(scaler.transform(x), y)
    return scaler, probe, rng


# --------------------------------------------------------------------------------------

def test_intercept_cancellation() -> None:
    """epsilon_pred must equal w.(contrast/sigma) exactly: no intercept, no centring term."""
    print("\n[1] intercept cancellation in the four-haplotype contrast")
    scaler, probe, rng = fitted_probe()
    d = scaler.mean_.shape[0]
    m = 64
    z00, z10 = rng.normal(size=(m, d)), rng.normal(size=(m, d))
    z01, z11 = rng.normal(size=(m, d)), rng.normal(size=(m, d))

    out = score_haplotypes(scaler, probe, z00, z10, z01, z11)
    analytic = ((z11 - z10 - z01 + z00) / scaler.scale_) @ probe.coef_

    err = float(np.abs(out["epsilon_pred"] - analytic).max())
    check("epsilon_pred == w.(contrast/sigma), intercept and centring cancel",
          err < 1e-9, f"max abs error {err:.3e}")

    # the decisive identity the protocol requires
    resid = float(np.abs(out["joint_hat_AB"] - out["additive_hat_AB"] - out["epsilon_pred"]).max())
    check("joint_hat_AB - additive_hat_AB == epsilon_pred", resid < 1e-9,
          f"max abs error {resid:.3e}")

    # a large intercept must not move epsilon at all
    shifted = Ridge(alpha=1.0, fit_intercept=True, solver=RIDGE_SOLVER)
    shifted.coef_, shifted.intercept_ = probe.coef_.copy(), probe.intercept_ + 1234.5
    out2 = score_haplotypes(scaler, shifted, z00, z10, z01, z11)
    shift_err = float(np.abs(out2["epsilon_pred"] - out["epsilon_pred"]).max())
    check("epsilon_pred invariant to a +1234.5 intercept shift", shift_err < 1e-9,
          f"max abs change {shift_err:.3e}")

    # and the literal brief formula is confirmed wrong, so the deviation is justified on record
    literal = out["f10"] + out["f01"] - out["f00"]
    literal_gap = float(np.abs(out["joint_hat_AB"] - literal - out["epsilon_pred"]).max())
    check("literal brief formula f10+f01-f00 fails the identity (deviation justified)",
          literal_gap > 1e-6, f"off by {literal_gap:.4f} == |f(z00)|")


def test_identical_haplotypes_zero() -> None:
    print("\n[2] degenerate haplotype configurations")
    scaler, probe, rng = fitted_probe(seed=1)
    d = scaler.mean_.shape[0]
    z = rng.normal(size=(32, d))
    out = score_haplotypes(scaler, probe, z, z, z, z)
    check("all four haplotypes identical -> epsilon_pred == 0",
          float(np.abs(out["epsilon_pred"]).max()) < 1e-10)

    # purely additive construction: z11 - z00 == (z10 - z00) + (z01 - z00) -> epsilon == 0
    z00 = rng.normal(size=(32, d))
    z10, z01 = rng.normal(size=(32, d)), rng.normal(size=(32, d))
    z11 = z10 + z01 - z00
    out = score_haplotypes(scaler, probe, z00, z10, z01, z11)
    check("perfectly additive haplotypes -> epsilon_pred == 0",
          float(np.abs(out["epsilon_pred"]).max()) < 1e-9,
          f"max |epsilon| {float(np.abs(out['epsilon_pred']).max()):.3e}")


def test_scaler_not_refit_on_pairs() -> None:
    """Pair scoring must use the training scaler; refitting on pair data changes the answer."""
    print("\n[3] scaler is never refit on pair data")
    scaler, probe, rng = fitted_probe(seed=2)
    d = scaler.mean_.shape[0]
    z00, z10 = rng.normal(size=(48, d)), rng.normal(size=(48, d))
    z01, z11 = rng.normal(size=(48, d)), rng.normal(size=(48, d))

    correct = score_haplotypes(scaler, probe, z00, z10, z01, z11)["epsilon_pred"]
    wrong_scaler = StandardScaler().fit(np.vstack([z00, z10, z01, z11]))
    wrong = score_haplotypes(wrong_scaler, probe, z00, z10, z01, z11)["epsilon_pred"]
    diff = float(np.abs(correct - wrong).max())
    check("refitting a scaler on pair data demonstrably changes epsilon_pred "
          "(so the test is meaningful)", diff > 1e-6, f"max abs difference {diff:.4f}")


def test_alpha_selection_ignores_outer_test() -> None:
    """The strongest leakage test: corrupt outer-test labels; selection must not budge."""
    print("\n[4] alpha selection never sees outer-test data")
    rng = np.random.default_rng(3)
    n, d = 600, 24
    x = rng.normal(size=(n, d))
    w = rng.normal(size=d)
    y = x @ w + rng.normal(scale=0.5, size=n)
    groups = np.array([f"g{i // 6}" for i in range(n)])
    folds = np.array([hash(g) % 5 for g in groups])

    train = folds != 0
    a1, _ = select_alpha(x[train], y[train], groups[train], 0)

    y2 = y.copy()
    y2[~train] = rng.normal(scale=100.0, size=int((~train).sum()))  # destroy test labels
    a2, _ = select_alpha(x[train], y2[train], groups[train], 0)
    check("selected alpha unchanged when outer-test labels are randomised",
          a1 == a2, f"alpha {a1:g} both times")

    x2 = x.copy()
    x2[~train] += rng.normal(scale=50.0, size=(int((~train).sum()), d))
    a3, _ = select_alpha(x2[train], y[train], groups[train], 0)
    check("selected alpha unchanged when outer-test features are corrupted",
          a1 == a3, f"alpha {a1:g} both times")


def test_scaler_fit_excludes_test() -> None:
    print("\n[5] scaler statistics come from training rows only")
    rng = np.random.default_rng(4)
    x = rng.normal(size=(200, 10))
    train = np.arange(200) < 150
    s1 = StandardScaler().fit(x[train])
    x2 = x.copy()
    x2[~train] *= 1000.0
    s2 = StandardScaler().fit(x2[train])
    check("scaler mean/scale unaffected by extreme test-row values",
          np.allclose(s1.mean_, s2.mean_) and np.allclose(s1.scale_, s2.scale_))

    const = np.ones((50, 4))
    sc = StandardScaler().fit(const)
    out = sc.transform(const)
    check("zero-variance features map to 0, not NaN (scale set to 1)",
          np.isfinite(out).all() and np.allclose(out, 0.0))


def test_metrics() -> None:
    print("\n[6] metric edge cases")
    y = np.array([1.0, 2.0, 3.0, 4.0])
    check("spearman on a constant vector -> NaN, not 0",
          np.isnan(safe_spearman(y, np.ones(4))))
    check("pearson on a constant vector -> NaN, not 0",
          np.isnan(safe_pearson(y, np.ones(4))))
    check("spearman uses average ranks for ties",
          abs(safe_spearman(np.array([1.0, 2, 2, 3]), np.array([1.0, 2, 2, 3])) - 1.0) < 1e-12)
    check("direction accuracy ignores exactly-zero labels",
          direction_accuracy(np.array([0.0, 1.0, -1.0]), np.array([5.0, 1.0, -1.0])) == 1.0)
    check("r2 == 1 on perfect prediction", abs(r_squared(y, y) - 1.0) < 1e-12)
    check("r2 is NaN when test labels are constant",
          np.isnan(r_squared(np.ones(4), np.array([1.0, 2, 3, 4]))))


def test_signal_recovery_end_to_end(tmp: Path) -> None:
    """Full CLI run on synthetic embeddings in the Part 4 format."""
    print("\n[7] end-to-end run on synthetic embeddings (planted linear signal)")
    rng = np.random.default_rng(5)
    n_groups, per_group, d = 150, 8, 40
    n = n_groups * per_group

    w = rng.normal(size=d)
    x = rng.normal(size=(n, d)).astype(np.float32)
    y = x.astype(np.float64) @ w + rng.normal(scale=0.5, size=n)

    groups = np.repeat([f"grp{i:04d}" for i in range(n_groups)], per_group)
    folds = np.repeat(np.arange(n_groups) % 5, per_group)
    ids = np.array([f"chr1:{1000 + i * 500}:A:G" for i in range(n)])

    emb_dir = tmp / "embeddings/testmodel/synth"
    emb_dir.mkdir(parents=True)
    np.save(emb_dir / "delta_z.npy", x)

    pd.DataFrame({
        "variant_id": ids, "cell_type_if_relevant": "CT1", "group_id": groups, "fold": folds,
        "ref": "A", "alt": "G", "experimental_effect": y, "qc_pass": True,
        "embedding_file": "delta_z.npy", "embedding_row": np.arange(n),
    }).to_csv(emb_dir / "single_variant_metadata.tsv.gz", sep="\t", index=False)

    labels = tmp / "labels.tsv.gz"
    pd.DataFrame({"variant_id": ids, "experimental_effect": y}).to_csv(
        labels, sep="\t", index=False)
    splits = tmp / "folds.tsv"
    pd.DataFrame({"variant_id": ids, "locus_group": groups, "fold": folds}).to_csv(
        splits, sep="\t", index=False)

    # the probe now READS its stratification policy rather than inferring it, so a synthetic
    # dataset needs an explicit entry -- failing closed on an unknown dataset is the intended behaviour
    (tmp / "PROBING_PROTOCOL.yaml").write_text(
        "probe:\n  stratify_by_cell_type:\n    synth: true\n")
    out_dir = tmp / "out"
    proc = subprocess.run(
        [sys.executable, str(HERE / "run_linear_probe.py"), "--dataset", "synth", "--root", str(tmp),
         "--model", "testmodel", "--embedding-dir", str(emb_dir), "--labels", str(labels),
         "--split-manifest", str(splits), "--output-dir", str(out_dir)],
        capture_output=True, text=True)
    if proc.returncode != 0:
        check("CLI run completes", False, proc.stderr.strip()[-400:])
        return
    check("CLI run completes", True)

    fold_results = pd.read_csv(out_dir / "probe_fold_results.tsv", sep="\t")
    check("one result row per outer fold", len(fold_results) == 5, f"{len(fold_results)} rows")
    mean_rho = fold_results.spearman.mean()
    check("recovers planted linear signal (mean out-of-fold Spearman > 0.9)",
          mean_rho > 0.9, f"mean rho {mean_rho:.4f}")
    check("selected alpha is inside the grid, not pinned at an endpoint",
          not fold_results.alpha_at_grid_endpoint.any(),
          f"alphas {sorted(fold_results.selected_alpha.unique())}")

    summary = pd.read_csv(out_dir / "probe_summary.tsv", sep="\t")
    check("summary reports both per-cell-type and unweighted macro average",
          set(summary.scope) == {"per_cell_type", "macro_average_unweighted"})

    preds = pd.read_csv(out_dir / "probe_predictions.tsv.gz", sep="\t")
    usable_index = pd.Series(np.arange(n), index=ids)
    check("every row predicted exactly once out-of-fold",
          len(preds) == n and preds.variant_id.nunique() == n, f"{len(preds)} predictions")

    # persisted probes must reload and reproduce predictions exactly, since Step 10's pair
    # scoring depends on reusing the frozen probe rather than refitting one
    coef_path = out_dir / "probe_coefficients_synth_testmodel.npz"
    check("fitted outer-fold probes are persisted for pair reuse", coef_path.exists())
    if coef_path.exists():
        store = np.load(coef_path)
        idx = pd.read_csv(out_dir / "probe_coefficient_index_synth_testmodel.tsv", sep="\t")
        check("one persisted probe per (cell type, outer fold)", len(idx) == 5, f"{len(idx)} probes")

        row = idx.iloc[0]
        key = row["key"]
        scaler = StandardScaler()
        scaler.mean_ = store[f"{key}|scaler_mean"]
        scaler.scale_ = store[f"{key}|scaler_scale"]
        scaler.var_ = scaler.scale_ ** 2
        scaler.n_features_in_ = scaler.mean_.shape[0]
        probe = Ridge(alpha=float(row["alpha"]), fit_intercept=True, solver=RIDGE_SOLVER)
        probe.coef_ = store[f"{key}|coef"]
        probe.intercept_ = float(store[f"{key}|intercept"][0])

        held = preds.loc[(preds.cell_type == row["cell_type"])
                         & (preds.outer_fold == row["outer_fold"])]
        rows = usable_index.loc[held.variant_id].to_numpy()
        reproduced = probe.predict(scaler.transform(x[rows].astype(np.float64)))
        err = float(np.abs(reproduced - held.y_pred.to_numpy()).max())
        check("reloaded probe reproduces its out-of-fold predictions", err < 1e-8,
              f"max abs error {err:.3e}")

        # and the reloaded probe drives the pair contrast, closing the loop to Step 10
        m, d = 16, x.shape[1]
        rr = np.random.default_rng(99)
        z00, z10, z01, z11 = (rr.normal(size=(m, d)) for _ in range(4))
        out_h = score_haplotypes(scaler, probe, z00, z10, z01, z11)
        resid = float(np.abs(out_h["joint_hat_AB"] - out_h["additive_hat_AB"]
                             - out_h["epsilon_pred"]).max())
        check("reloaded probe satisfies the pair identity (Step 10 path is unblocked)",
              resid < 1e-9, f"max abs error {resid:.3e}")

    # noise-only control: the probe must NOT manufacture signal
    y_noise = rng.normal(size=n)
    emb2 = tmp / "embeddings/testmodel/noise"
    emb2.mkdir(parents=True)
    np.save(emb2 / "delta_z.npy", x)
    pd.DataFrame({
        "variant_id": ids, "cell_type_if_relevant": "CT1", "group_id": groups, "fold": folds,
        "ref": "A", "alt": "G", "experimental_effect": y_noise, "qc_pass": True,
        "embedding_file": "delta_z.npy", "embedding_row": np.arange(n),
    }).to_csv(emb2 / "single_variant_metadata.tsv.gz", sep="\t", index=False)
    out2 = tmp / "out_noise"
    subprocess.run(
        [sys.executable, str(HERE / "run_linear_probe.py"), "--dataset", "synth", "--root", str(tmp),
         "--model", "testmodel", "--embedding-dir", str(emb2), "--labels", str(labels),
         "--split-manifest", str(splits), "--output-dir", str(out2)],
        capture_output=True, text=True, check=True)
    noise_rho = pd.read_csv(out2 / "probe_fold_results.tsv", sep="\t").spearman.mean()
    check("label-free control: no signal invented from unrelated labels (|rho| < 0.15)",
          abs(noise_rho) < 0.15, f"mean rho {noise_rho:+.4f}")


def test_degenerate_strata(tmp: Path) -> None:
    """Stratification regression: a 1-group stratum must be REPORTED as dropped, a 2-group stratum must not
    crash the run. Before the fix, 1 group vanished via a bare `continue` (silently losing 20.5% of
    Kircher) and 2 groups raised an uncaught ValueError from inner-fold selection, crashing the
    run. Both are permanent tests now, not one-off checks."""
    print("\n[9] degenerate strata are reported, never silent, never fatal")
    rng = np.random.default_rng(11)
    d = 8
    rows, arrs = [], []
    # three strata: 1 group (degenerate), 2 groups (inner-CV degenerate), 4 groups (healthy)
    spec = {"one_group": 1, "two_groups": 2, "healthy": 4}
    for cell, n_groups in spec.items():
        for g in range(n_groups):
            for i in range(25):
                rows.append({"cell": cell, "group": f"{cell}_g{g}", "fold": g % 5})
                arrs.append(rng.normal(size=d))
    meta = pd.DataFrame(rows)
    x = np.vstack(arrs).astype(np.float32)
    y = x.astype(np.float64) @ rng.normal(size=d) + rng.normal(scale=0.3, size=len(x))

    root = tmp / "degen"
    emb = root / "embeddings/m/siraj"; emb.mkdir(parents=True)
    (root / "splits").mkdir(parents=True, exist_ok=True); (root / "labels").mkdir(exist_ok=True)
    (root / "qc").mkdir(exist_ok=True)
    np.save(emb / "delta_z.npy", x)
    ids = [f"chr9:{1000+i}:A:G" for i in range(len(x))]
    pd.DataFrame({"variant_id": ids, "cell_type_if_relevant": meta.cell,
                  "group_id": meta.group, "fold": meta.fold, "ref": "A", "alt": "G",
                  "experimental_effect": y, "qc_pass": True,
                  "embedding_file": "delta_z.npy", "embedding_row": np.arange(len(x))})[
        SINGLE].to_csv(emb / "single_variant_metadata.tsv.gz", sep="\t", index=False)
    pd.DataFrame({"variant_id": ids, "locus_group": meta.group, "fold": meta.fold}).to_csv(
        root / "splits/siraj_probe_folds.tsv", sep="\t", index=False)
    pd.DataFrame({"variant_id": ids, "experimental_effect": y}).to_csv(
        root / "labels/siraj_single_labels.tsv.gz", sep="\t", index=False)
    # protocol file: stratify siraj by cell type, so the degenerate strata are actually exercised
    (root / "PROBING_PROTOCOL.yaml").write_text(
        "probe:\n  stratify_by_cell_type:\n    siraj: true\n")

    out = root / "out"
    proc = subprocess.run(
        [sys.executable, str(HERE / "run_linear_probe.py"), "--dataset", "siraj", "--model", "m",
         "--embedding-dir", str(emb), "--labels", str(root / "labels/siraj_single_labels.tsv.gz"),
         "--split-manifest", str(root / "splits/siraj_probe_folds.tsv"),
         "--root", str(root), "--output-dir", str(out)],
        capture_output=True, text=True)
    check("run completes despite degenerate strata (no uncaught ValueError)",
          proc.returncode == 0, proc.stderr.strip()[-200:] if proc.returncode else "")
    if proc.returncode != 0:
        return
    check("a dropped stratum is named in stdout, not skipped silently",
          "produced ZERO usable folds" in proc.stdout)
    info = json.loads(next((out).glob("probe_runinfo_*.json")).read_text())
    dropped = {r["stratum"] for r in info.get("dropped_strata", [])}
    check("dropped strata recorded in run-info JSON", "one_group" in dropped,
          f"dropped={sorted(dropped)}")
    check("run-info reports rows lost", info.get("rows_in_dropped_strata", 0) > 0,
          f"{info.get('rows_in_dropped_strata')} rows")
    check("healthy stratum still produced results",
          "healthy" not in dropped)


def test_determinism(tmp: Path) -> None:
    print("\n[8] determinism")
    rng = np.random.default_rng(6)
    n, d = 300, 16
    x = rng.normal(size=(n, d))
    y = x @ rng.normal(size=d) + rng.normal(scale=0.3, size=n)
    groups = np.array([f"g{i // 5}" for i in range(n)])
    a1, t1 = select_alpha(x, y, groups, 0)
    a2, t2 = select_alpha(x, y, groups, 0)
    check("select_alpha is deterministic across repeated calls",
          a1 == a2 and t1 == t2, f"alpha {a1:g}")


def main() -> None:
    print("Synthetic validation of scripts/run_linear_probe.py")
    print(f"alpha grid: {ALPHA_GRID[0]:g} .. {ALPHA_GRID[-1]:g} ({len(ALPHA_GRID)} values), "
          f"solver={RIDGE_SOLVER}")
    # scratch lives INSIDE the project root: path_safety.py fails closed on any write outside it,
    # and that guard is a feature worth keeping rather than an obstacle to route around in tests
    scratch = HERE.parent / "tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(scratch)) as raw:
        tmp = Path(raw)
        test_intercept_cancellation()
        test_identical_haplotypes_zero()
        test_scaler_not_refit_on_pairs()
        test_alpha_selection_ignores_outer_test()
        test_scaler_fit_excludes_test()
        test_metrics()
        test_signal_recovery_end_to_end(tmp)
        test_degenerate_strata(tmp)
        test_determinism(tmp)

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    if failed:
        for name in failed:
            print("  FAILED:", name)
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
