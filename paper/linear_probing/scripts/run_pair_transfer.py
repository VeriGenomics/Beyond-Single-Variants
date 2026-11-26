#!/usr/bin/env python3
"""Single -> pair transfer (Parts 8-13): the pair-scoring CLI for run_linear_probe.py.

run_linear_probe.py provides `score_haplotypes()` without a CLI. Nothing about the algebra changes
here: this reloads the frozen per-fold probes and calls `score_haplotypes()` unmodified.

LOCUS-HELD-OUT, ENFORCED BY CONSTRUCTION
    A pair at locus L is scored ONLY by the probe whose OUTER-TRAINING set excluded L -- i.e. the
    probe fitted with L's fold held out. This is why run_linear_probe.py persists every outer-fold probe rather than
    just a final model: with one global probe there would be no way to score a pair without having
    trained on its own locus. Any pair whose fold has no saved probe is skipped and reported, never
    scored with the wrong one.

    The probe is never refit, and no scaler is ever fitted on pair data. The scaler applied to the
    four raw haplotype embeddings is the one fitted on that fold's single-variant training rows.

WHAT IS COMPUTED (all three are first-class, saved outputs -- Part 8)
    epsilon_pred    = f(z11) - f(z10) - f(z01) + f(z00)
    joint_hat_AB    = f(z11) - f(z00)
    additive_hat_AB = f(z10) + f(z01) - 2*f(z00)
    and the identity joint - additive == epsilon is asserted numerically on the real data.

    The additive-baseline comparison is the decisive test, not the raw joint-effect fit: a probe can
    predict joint effects well simply by summing marginals, which demonstrates nothing about
    interaction.

GROUND TRUTH (Parts 11-12)
    Siraj: mpra_epsilon / siraj_non_additive_flag / siraj_interaction_type.
    Abell: mpra_epsilon / abell_non_additive_flag.
    The naive ALTALT - ALTREF - REFALT + REFREF reconstruction is NEVER used as a label; those
    columns exist in the source tables and are deliberately ignored.

    T2 = Spearman/Pearson of epsilon_pred against the official continuous epsilon.
    T3 = ranking by |epsilon_pred| against the official significance flag (AUROC/AUPRC). The
         unsigned magnitude is used to avoid the signed allele-recoding ambiguity Part 11 warns of.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "lib"))

from extract_pair_representations import PAIR_TABLES, stable_pair_id, variant_key  # noqa: E402
from io_utils import atomic_json, atomic_tsv  # noqa: E402
from path_safety import PROJECT_ROOT  # noqa: E402
from run_linear_probe import RIDGE_SOLVER, score_haplotypes  # noqa: E402

HAPLOTYPES = ("00", "10", "01", "11")
TIER = "SECONDARY_LAYER_SWEEP"

# GROUND-TRUTH SOURCES. Abell's flag does NOT come from the original pair table.
#
# `data/abell_pair_level_table.hg38.tsv` carries `abell_non_additive_flag` with 67 positives, and
# that column is byte-for-byte `deprecated_joint_haplotype_flag` in the curated pair labels (verified: identical
# on all 2,038 rows). It flags joint-haplotype hits, not interaction. The corrected label is
# `abell_official_nonadditive_flag` in the curated labels/abell_pair_labels.tsv.gz: 19 positives.
#
# These are not nested. Only 3 of the deprecated 67 are also official positives, so this is a
# different label rather than a stricter threshold on the same one -- using the old column would
# have measured largely the wrong phenomenon, not merely an inflated version of the right one.
#
# mpra_epsilon is identical in both files (present for all 2,038 pairs), so only the flag moves.
GROUND_TRUTH = {
    "siraj": {"source": "pair_table", "epsilon": "mpra_epsilon",
              "flag": "siraj_non_additive_flag", "interaction_type": "siraj_interaction_type"},
    "abell": {"source": "curated_labels", "epsilon": "mpra_epsilon",
              "flag": "abell_official_nonadditive_flag", "interaction_type": None},
}
CURATED_PAIR_LABELS = {"abell": "labels/abell_pair_labels.tsv.gz"}


def load_probes(results_dir: Path, dataset: str, model: str) -> dict:
    """Reload the frozen per-(cell type, outer fold) probes persisted by run_linear_probe.py."""
    npz = results_dir / f"probe_coefficients_{dataset}_{model}.npz"
    idx = results_dir / f"probe_coefficient_index_{dataset}_{model}.tsv"
    if not (npz.exists() and idx.exists()):
        raise SystemExit(f"no frozen probes at {npz} -- run the single-variant probe first")
    store = np.load(npz)
    index = pd.read_csv(idx, sep="\t")
    probes = {}
    for r in index.itertuples(index=False):
        scaler = StandardScaler()
        scaler.mean_ = store[f"{r.key}|scaler_mean"]
        scaler.scale_ = store[f"{r.key}|scaler_scale"]
        scaler.var_ = scaler.scale_ ** 2
        scaler.n_features_in_ = scaler.mean_.shape[0]
        probe = Ridge(alpha=float(r.alpha), fit_intercept=True, solver=RIDGE_SOLVER)
        probe.coef_ = store[f"{r.key}|coef"]
        probe.intercept_ = float(store[f"{r.key}|intercept"][0])
        probes[(str(r.cell_type), int(r.outer_fold))] = (scaler, probe)
    return probes


def load_pair_embeddings(pair_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    metas = sorted(glob.glob(str(pair_dir / "delta_z.shard-*.meta.tsv.gz")))
    if not metas:
        raise SystemExit(f"no pair shards in {pair_dir}")
    frames, arrays, offset = [], [], 0
    for m in metas:
        # haplotype MUST be read as a string: pandas infers 00/10/01/11 as integers, turning
        # "00"->0 and "01"->1, which silently breaks the pivot into the four haplotype columns.
        meta = pd.read_csv(m, sep="\t", low_memory=False, dtype={"haplotype": str})
        arr = np.load(str(m).replace(".meta.tsv.gz", ".npy"))
        meta["global_row"] = np.arange(len(meta)) + offset
        offset += len(arr)
        frames.append(meta)
        arrays.append(arr)
    return pd.concat(frames, ignore_index=True), np.vstack(arrays)


def official_labels(dataset: str, root: Path = PROJECT_ROOT) -> pd.DataFrame:
    gt = GROUND_TRUTH[dataset]
    if gt["source"] == "curated_labels":
        table = pd.read_csv(root / CURATED_PAIR_LABELS[dataset], sep="\t", low_memory=False)
    else:
        table = pd.read_csv(PAIR_TABLES[dataset], sep="\t", low_memory=False)
    table["variant_a"] = [variant_key(*r) for r in
                          table[["chrom1", "pos1", "ref1", "alt1"]].itertuples(index=False)]
    table["variant_b"] = [variant_key(*r) for r in
                          table[["chrom2", "pos2", "ref2", "alt2"]].itertuples(index=False)]
    table["pair_id"] = [stable_pair_id(dataset, a, b)
                        for a, b in zip(table.variant_a, table.variant_b)]
    keep = {"pair_id": "pair_id", gt["epsilon"]: "epsilon_exp", gt["flag"]: "epistasis_label"}
    if gt["interaction_type"]:
        keep[gt["interaction_type"]] = "interaction_type"
    out = table[list(keep)].rename(columns=keep)

    # AGGREGATION ACROSS CELL TYPES -- the naive .first() here was WRONG and cost most positives.
    # Siraj's flag is per (pair, cell type): all 178 positive pairs are flagged in EXACTLY ONE cell
    # type and none in all of them, so taking whichever cell type sorted first found only 39 of 178.
    # The pair-level label is therefore "non-additive in ANY cell type" (178 / 2,504 = 7.1%).
    # mpra_epsilon does not vary across a pair's cell-type rows (0 pairs with >1 distinct value), so
    # taking the first non-null value is exact rather than an approximation. It exists for only the
    # 178 flagged pairs, which is what bounds the T2 continuous analysis.
    agg = {"epistasis_label": ("epistasis_label", "max"),
           "epsilon_exp": ("epsilon_exp", "first")}
    if "interaction_type" in out.columns:
        agg["interaction_type"] = ("interaction_type", "first")
    numeric = out.copy()
    numeric["epistasis_label"] = (numeric.epistasis_label.fillna(0).astype(float) > 0)
    # first() skips NaN in pandas groupby, so epsilon_exp picks up the flagged row's value
    return numeric.groupby("pair_id", as_index=False).agg(**agg)


def auroc_auprc(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float("nan"), float("nan")
    return float(roc_auc_score(labels, scores)), float(average_precision_score(labels, scores))


def evaluate(pred: pd.DataFrame, dataset: str, model: str, layer: str) -> list[dict]:
    rows = []
    n_pairs = len(pred)
    have_eps = pred.epsilon_exp.notna()
    lab = pred.epistasis_label.fillna(False).astype(bool).to_numpy()

    # T2 -- continuous agreement with the study's OFFICIAL epsilon
    if have_eps.sum() >= 3:
        e, p = pred.loc[have_eps, "epsilon_exp"].to_numpy(), pred.loc[have_eps, "epsilon_pred"].to_numpy()
        rows.append({"metric_block": "T2_continuous", "n": int(have_eps.sum()),
                     "spearman": float(spearmanr(e, p).correlation),
                     "pearson": float(pearsonr(e, p)[0])})
    # T3 -- detection by |epsilon_pred| (unsigned, per Part 11)
    auroc, auprc = auroc_auprc(lab, np.abs(pred.epsilon_pred.to_numpy()))
    rows.append({"metric_block": "T3_detection", "n": n_pairs, "n_positive": int(lab.sum()),
                 "auroc": auroc, "auprc": auprc,
                 "positive_rate": float(lab.mean()) if n_pairs else float("nan")})
    # the decisive additive-baseline comparison
    rows.append({"metric_block": "additive_baseline", "n": n_pairs,
                 "corr_joint_vs_additive": float(spearmanr(pred.joint_hat_AB,
                                                           pred.additive_hat_AB).correlation),
                 "mean_abs_epsilon_pred": float(np.abs(pred.epsilon_pred).mean()),
                 "mean_abs_joint_hat": float(np.abs(pred.joint_hat_AB).mean()),
                 "epsilon_share_of_joint": float(np.abs(pred.epsilon_pred).mean()
                                                 / max(1e-12, np.abs(pred.joint_hat_AB).mean()))})
    for r in rows:
        r.update({"analysis_tier": TIER, "dataset": dataset, "model": model, "layer": layer,
                  "protocol": "primary_locus_held_out",
                  "primary_layer": "not designated at run time (see predictions/glm_probe_layers.tsv)"})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=["siraj", "abell"])
    ap.add_argument("--layers", nargs="*", default=[])
    ap.add_argument("--root", default=str(PROJECT_ROOT))
    args = ap.parse_args()
    root = Path(args.root).resolve()

    base = root / f"embeddings/{args.model}/{args.dataset}/by_layer"
    layer_dirs = [d for d in sorted(base.iterdir()) if d.is_dir() and (d / "pairs").exists()]
    if args.layers:
        layer_dirs = [d for d in layer_dirs if d.name in args.layers]
    if not layer_dirs:
        raise SystemExit(f"no layer directories with pair shards under {base}")

    truth = official_labels(args.dataset, root)
    all_pred, all_metrics = [], []

    for layer_dir in layer_dirs:
        layer = layer_dir.name
        sweep = root / f"single_variant_results/secondary_layer_sweep/{args.model}/{args.dataset}/{layer}"
        try:
            probes = load_probes(sweep, args.dataset, args.model)
        except SystemExit as exc:
            print(f"[skip] {layer}: {exc}", flush=True)
            continue

        meta, arr = load_pair_embeddings(layer_dir / "pairs")
        wide = meta.pivot(index=["pair_id", "group_id", "fold"],
                          columns="haplotype", values="global_row").reset_index()
        complete = wide[list(HAPLOTYPES)].notna().all(axis=1)
        dropped = int((~complete).sum())
        wide = wide.loc[complete]

        cell_types = sorted({c for c, _ in probes})
        per_cell = []
        for cell in cell_types:
            frames = []
            for fold, grp in wide.groupby("fold"):
                key = (cell, int(fold))
                if key not in probes:
                    continue          # never score a locus with a probe that trained on it
                scaler, probe = probes[key]
                z = {h: arr[grp[h].to_numpy().astype(int)] for h in HAPLOTYPES}
                out = score_haplotypes(scaler, probe, z["00"], z["10"], z["01"], z["11"])
                resid = float(np.abs(out["joint_hat_AB"] - out["additive_hat_AB"]
                                     - out["epsilon_pred"]).max())
                if resid > 1e-6:
                    raise SystemExit(f"identity violated on real data: {resid:.3e}")
                frames.append(pd.DataFrame({
                    "pair_id": grp.pair_id.to_numpy(), "group_id": grp.group_id.to_numpy(),
                    "fold": int(fold), "cell_type": cell,
                    "epsilon_pred": out["epsilon_pred"], "joint_hat_AB": out["joint_hat_AB"],
                    "additive_hat_AB": out["additive_hat_AB"]}))
            if frames:
                per_cell.append(pd.concat(frames, ignore_index=True))
        if not per_cell:
            print(f"[skip] {layer}: no usable (cell type, fold) probes", flush=True)
            continue

        pred = pd.concat(per_cell, ignore_index=True)
        # macro across cell types: one value per pair, cell types weighted equally
        agg = pred.groupby(["pair_id", "group_id", "fold"], as_index=False)[
            ["epsilon_pred", "joint_hat_AB", "additive_hat_AB"]].mean()
        agg = agg.merge(truth, on="pair_id", how="left")
        agg["model"], agg["dataset"], agg["layer"] = args.model, args.dataset, layer
        agg["protocol"] = "primary_locus_held_out"
        all_pred.append(agg)
        metrics = evaluate(agg, args.dataset, args.model, layer)
        all_metrics += metrics
        t3 = next(m for m in metrics if m["metric_block"] == "T3_detection")
        t2 = next((m for m in metrics if m["metric_block"] == "T2_continuous"), None)
        print(f"  {layer:22} n={t3['n']:>5} pos={t3['n_positive']:>4} "
              f"AUROC={t3['auroc']:.4f} AUPRC={t3['auprc']:.4f}"
              + (f"  T2 rho={t2['spearman']:+.4f}" if t2 else "")
              + (f"  (dropped {dropped} incomplete)" if dropped else ""), flush=True)

    if not all_pred:
        raise SystemExit("no layer produced pair predictions")
    out_dir = root / "pair_transfer_results"
    atomic_tsv(pd.concat(all_pred, ignore_index=True),
               out_dir / f"pair_predictions_{args.model}_{args.dataset}.tsv.gz")
    atomic_tsv(pd.DataFrame(all_metrics),
               out_dir / f"pair_metrics_{args.model}_{args.dataset}.tsv")
    print(f"\nwrote pair_transfer_results/pair_{{predictions,metrics}}_{args.model}_"
          f"{args.dataset}.*", flush=True)


if __name__ == "__main__":
    main()
