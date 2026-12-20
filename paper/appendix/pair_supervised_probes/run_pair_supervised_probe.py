#!/usr/bin/env python3
"""Appendix C.3 / Table C3: Interaction-aware (pair-supervised) linear probes.

Tests whether adding double-variant training examples to the single-variant
ridge probes improves held-out interaction prediction on frozen representations.

Protocol (matching PROBING_PROTOCOL.yaml v1.0.3 and paper/linear_probing/scripts/run_linear_probe.py):
  - Same frozen embeddings, same locus-grouped 5-fold outer splits (seed 20260908).
  - Outer-training single-variant examples: h(ALT) - h(REF) -> y_ALT - y_REF.
  - Added double-variant examples from outer-training folds only (held-out loci never enter training):
      * joint:        h(AB) - h(REF) -> y_AB - y_REF
      * epsilon:      h(AB) - h(A) - h(B) + h(REF) -> measured epsilon (ref/alt orientation)
      * epsilon_only: double-variant epsilon examples only (no single-variant examples)
  - Supervision levels: 0, 4, 8, 16, 40, 64, 80% of all pairs
    (= 0, 5, 10, 20, 50, 80, 100% of outer training-fold pairs; nested per-fold order).
  - Ridge probe: StandardScaler fit on training rows + Ridge(alpha, fit_intercept=True, solver='cholesky'),
    alpha in np.logspace(-6, 6, 13) selected by 5-fold group-disjoint inner CV maximizing
    (mean_inner_spearman, -mean_inner_rmse, -alpha).
  - Evaluation: held-out four-haplotype contrast
      epsilon_hat = f[h(AB)] - f[h(A)] - f[h(B)] + f[h(REF)]
    against ref/alt-coded measured epsilon (Siraj: 143 T2 pairs / 128 loci;
    Abell: QC-passed SNV-SNV pairs / 304 loci and 1,673 common-set pairs / 297 loci).
  - Uncertainty: 2,000-resample paired locus-cluster bootstrap 95% CI for Delta rho (80% - 0%).

Supports all five paper models (Enformer, Borzoi, AlphaGenome, NT, Evo 2) via a unified
embedding loader (S2F flat layout or gLM sharded by_layer layout). Uses exact sufficient
statistics + Cholesky factorization verified to <1e-10 against scikit-learn Ridge.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = SCRIPT_DIR.parents[2]
sys.path.insert(0, str(DEFAULT_REPO_ROOT / "paper/linear_probing/scripts"))
sys.path.insert(0, str(DEFAULT_REPO_ROOT / "paper/linear_probing/scripts/lib"))
from group_folds import balanced_group_folds  # noqa: E402

ALPHA_GRID = np.logspace(-6, 6, 13)
SEED = 20260908
CELL_ALIASES = {"HEPG2": "HepG2", "SKNSH": "SK-N-SH"}
TRAIN_FRACS = [0.0, 0.05, 0.10, 0.20, 0.50, 0.80, 1.00]
PCT_LABELS = {0.0: 0, 0.05: 4, 0.10: 8, 0.20: 16, 0.50: 40, 0.80: 64, 1.00: 80}


def stable_pair_id(dataset: str, a: str, b: str) -> str:
    canonical = "||".join(sorted((a, b)))
    return f"{dataset}_pair_{hashlib.sha256(canonical.encode()).hexdigest()[:20]}"


# ---------------------------------------------------------------------------
# Exact sufficient-statistics Cholesky ridge (verified against sklearn Ridge)
# ---------------------------------------------------------------------------

def suff_stats(X: np.ndarray, y: np.ndarray) -> dict:
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    if n == 0:
        return {"n": 0, "sx": np.zeros(d), "sx2": np.zeros(d), "G": np.zeros((d, d)), "Xy": np.zeros(d), "sy": 0.0}
    return {
        "n": int(n),
        "sx": X.sum(axis=0),
        "sx2": np.einsum("ij,ij->j", X, X),
        "G": X.T @ X,
        "Xy": X.T @ y,
        "sy": float(y.sum()),
    }


def add_stats(a: dict, b: dict) -> dict:
    return {k: a[k] + b[k] for k in ("n", "sx", "sx2", "G", "Xy", "sy")}


def sub_stats(a: dict, b: dict) -> dict:
    return {k: a[k] - b[k] for k in ("n", "sx", "sx2", "G", "Xy", "sy")}


def standardized_gram_from_stats(st: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    n = st["n"]
    mu = st["sx"] / n
    var = np.maximum(st["sx2"] / n - mu * mu, 0.0)
    sd = np.sqrt(var)
    sd[sd == 0.0] = 1.0
    ymu = st["sy"] / n
    inv_sd = 1.0 / sd
    Gc = st["G"] - n * np.outer(mu, mu)
    Gs = Gc * np.outer(inv_sd, inv_sd)
    Xyc = (st["Xy"] - ymu * st["sx"]) * inv_sd
    return mu, sd, Gs, Xyc, ymu


def solve_ridge_from_gram(Gs: np.ndarray, Xyc: np.ndarray, alpha: float) -> np.ndarray:
    d = Gs.shape[0]
    A = Gs.copy()
    A[np.diag_indices(d)] += alpha
    try:
        c, low = cho_factor(A, lower=True, check_finite=False)
        return cho_solve((c, low), Xyc, check_finite=False)
    except np.linalg.LinAlgError:
        return np.linalg.solve(A, Xyc)


def verify_solver_equivalence() -> None:
    rng = np.random.default_rng(42)
    X1, y1 = rng.normal(size=(140, 64)), rng.normal(size=140)
    X2, y2 = rng.normal(size=(60, 64)), rng.normal(size=60)
    Xv = rng.normal(size=(40, 64))
    X, y = np.vstack([X1, X2]), np.concatenate([y1, y2])
    st = add_stats(suff_stats(X1, y1), suff_stats(X2, y2))
    mu, sd, Gs, Xyc, ymu = standardized_gram_from_stats(st)
    for a in (1e-4, 1.0, 1e4):
        w = solve_ridge_from_gram(Gs, Xyc, a)
        p_fast = ((Xv - mu) / sd) @ w + ymu
        sc = StandardScaler().fit(X)
        reg = Ridge(alpha=a, fit_intercept=True, solver="cholesky").fit(sc.transform(X), y)
        p_ref = reg.predict(sc.transform(Xv))
        err = float(np.max(np.abs(p_fast - p_ref)))
        if err >= 1e-10:
            raise AssertionError(f"Cholesky sufficient-stats ridge mismatch: {err:.3e}")


def build_single_inner_cache(Xs: np.ndarray, ys: np.ndarray, gs: np.ndarray, outer_fold: int) -> dict:
    u_groups, counts = np.unique(gs, return_counts=True)
    sizes = dict(zip(u_groups.tolist(), counts.tolist()))
    g2f = balanced_group_folds(sizes, 5, SEED + 1000 + outer_fold)
    inner_f_s = np.array([g2f[g] for g in gs], dtype=np.int32)
    fold_stats = [suff_stats(Xs[inner_f_s == inf], ys[inner_f_s == inf]) for inf in range(5)]
    tot_stats = fold_stats[0]
    for inf in range(1, 5):
        tot_stats = add_stats(tot_stats, fold_stats[inf])
    return {"g2f": g2f, "inner_f_s": inner_f_s, "fold_stats": fold_stats, "tot_stats": tot_stats}


def _assign_group_fold(g: str, g2f: dict[str, int]) -> int:
    if g in g2f:
        return g2f[g]
    return int(hashlib.sha256(g.encode()).hexdigest()[:8], 16) % 5


def select_alpha_inner_parallel(
    Xs: np.ndarray, ys: np.ndarray,
    Xp: np.ndarray | None, yp: np.ndarray | None, gp: np.ndarray | None,
    single_cache: dict,
    workers: int = 8,
) -> float:
    """5-fold group-disjoint inner CV using cached single-variant sufficient stats.

    Every locus group in outer-train maps to one inner fold (from balanced_group_folds
    on outer-train groups), keeping singles and pairs from the same locus strictly together.
    """
    g2f = single_cache["g2f"]
    inner_f_s = single_cache["inner_f_s"]
    s_fold_stats = single_cache["fold_stats"]
    s_tot_stats = single_cache["tot_stats"]

    has_pairs = Xp is not None and len(Xp) > 0
    if has_pairs:
        inner_f_p = np.array([_assign_group_fold(str(g), g2f) for g in gp], dtype=np.int32)
        p_fold_stats = [suff_stats(Xp[inner_f_p == inf], yp[inner_f_p == inf]) for inf in range(5)]
        p_tot_stats = p_fold_stats[0]
        for inf in range(1, 5):
            p_tot_stats = add_stats(p_tot_stats, p_fold_stats[inf])
        tot_stats = add_stats(s_tot_stats, p_tot_stats)
        fold_stats = [add_stats(s_fold_stats[inf], p_fold_stats[inf]) for inf in range(5)]
    else:
        inner_f_p = None
        tot_stats = s_tot_stats
        fold_stats = s_fold_stats

    fold_data = []
    for inf in range(5):
        tr_st = sub_stats(tot_stats, fold_stats[inf])
        if tr_st["n"] < 3 or fold_stats[inf]["n"] < 3:
            continue
        mu, sd, Gs, Xyc, ymu = standardized_gram_from_stats(tr_st)
        iva_s = inner_f_s == inf
        if has_pairs:
            iva_p = inner_f_p == inf
            Xv = np.vstack([Xs[iva_s], Xp[iva_p]])
            yv = np.concatenate([ys[iva_s], yp[iva_p]])
        else:
            Xv = Xs[iva_s]
            yv = ys[iva_s]
        Xvs = (Xv - mu) / sd
        fold_data.append((inf, Gs, Xyc, ymu, Xvs, yv))

    tasks = [(fd_idx, float(a)) for fd_idx in range(len(fold_data)) for a in ALPHA_GRID]

    def _eval_task(task: tuple[int, float]) -> tuple[float, float, float]:
        fd_idx, a = task
        _, Gs, Xyc, ymu, Xvs, yv = fold_data[fd_idx]
        w = solve_ridge_from_gram(Gs, Xyc, a)
        p = Xvs @ w + ymu
        r = spearmanr(yv, p).statistic
        rho = 0.0 if np.isnan(r) else float(r)
        rmse = float(np.sqrt(np.mean((yv - p) ** 2)))
        return a, rho, rmse

    scores = {float(a): [] for a in ALPHA_GRID}
    rmses = {float(a): [] for a in ALPHA_GRID}
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for a, rho, rmse in ex.map(_eval_task, tasks):
                scores[a].append(rho)
                rmses[a].append(rmse)
    else:
        for t in tasks:
            a, rho, rmse = _eval_task(t)
            scores[a].append(rho)
            rmses[a].append(rmse)

    return float(max(ALPHA_GRID, key=lambda a: (np.mean(scores[float(a)]), -np.mean(rmses[float(a)]), -float(a))))


def select_alpha_pairs_only(Xp: np.ndarray, yp: np.ndarray, gp: np.ndarray, outer_fold: int, workers: int = 8) -> float:
    cache = build_single_inner_cache(Xp, yp, gp, outer_fold)
    return select_alpha_inner_parallel(Xp, yp, None, None, None, cache, workers=workers)


def paired_locus_bootstrap_ci(
    y: np.ndarray, p0: np.ndarray, p1: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = SEED
) -> tuple[float, float, float]:
    r0 = float(spearmanr(y, p0).statistic)
    r1 = float(spearmanr(y, p1).statistic)
    delta = r1 - r0
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by_g = [np.flatnonzero(groups == g) for g in ug]
    n_g = len(ug)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([idx_by_g[i] for i in draw])
        diffs[b] = spearmanr(y[idx], p1[idx]).statistic - spearmanr(y[idx], p0[idx]).statistic
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return delta, float(lo), float(hi)


# ---------------------------------------------------------------------------
# Unified embedding loaders (S2F flat layout & gLM sharded by_layer layout)
# ---------------------------------------------------------------------------

def resolve_embedding_dir(probing_root: Path, model: str, dataset: str, layer: str | None, override: Path | None) -> Path:
    if override is not None:
        return override
    if model in ("enformer", "borzoi", "alphagenome"):
        return probing_root / "embeddings" / model / dataset
    if not layer:
        raise ValueError(f"--layer is required for gLM model {model!r} unless --embedding-dir is set")
    return probing_root / "embeddings" / model / dataset / "by_layer" / layer


def is_sharded_dir(emb_dir: Path) -> bool:
    return (emb_dir / "pairs").is_dir() or bool(glob.glob(str(emb_dir / "delta_z.shard-*.meta.tsv.gz")))


def load_single_embeddings(emb_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    if is_sharded_dir(emb_dir):
        metas = sorted(glob.glob(str(emb_dir / "delta_z.shard-*.meta.tsv.gz")))
        if not metas:
            raise FileNotFoundError(f"No delta_z.shard-*.meta.tsv.gz found in {emb_dir}")
        frames, arrs, off = [], [], 0
        for m in metas:
            df = pd.read_csv(m, sep="\t", low_memory=False)
            arr = np.load(m.replace(".meta.tsv.gz", ".npy"))
            df["global_row"] = np.arange(len(df)) + off
            off += len(arr)
            frames.append(df)
            arrs.append(arr)
        return pd.concat(frames, ignore_index=True), np.vstack(arrs)
    sm = pd.read_csv(emb_dir / "single_variant_metadata.tsv.gz", sep="\t", low_memory=False)
    sm["global_row"] = sm["embedding_row"].to_numpy(dtype=np.int64)
    sx = np.load(emb_dir / "delta_z_0.npy", mmap_mode="r")
    return sm, sx


def load_pair_embeddings(emb_dir: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray], str]:
    """Returns (pair_meta_00_df, {00,10,01,11: ndarray}, id_kind in {'s2f','glm'})."""
    if is_sharded_dir(emb_dir):
        pdir = emb_dir / "pairs"
        metas = sorted(glob.glob(str(pdir / "delta_z.shard-*.meta.tsv.gz")))
        if not metas:
            raise FileNotFoundError(f"No pair shards found in {pdir}")
        frames, arrs, off = [], [], 0
        for m in metas:
            df = pd.read_csv(m, sep="\t", low_memory=False, dtype={"haplotype": str})
            arr = np.load(m.replace(".meta.tsv.gz", ".npy"))
            df["global_row"] = np.arange(len(df)) + off
            off += len(arr)
            frames.append(df)
            arrs.append(arr)
        pm = pd.concat(frames, ignore_index=True)
        px = np.vstack(arrs).astype(np.float64)
        wide = pm.pivot(index=["pair_id", "group_id", "fold"], columns="haplotype", values="global_row").reset_index()
        complete = wide[["00", "10", "01", "11"]].notna().all(axis=1)
        wide = wide.loc[complete].reset_index(drop=True)
        zs = {h: px[wide[h].to_numpy().astype(int)] for h in ("00", "10", "01", "11")}
        return wide[["pair_id", "group_id", "fold"]].copy(), zs, "glm"

    pm = pd.read_csv(emb_dir / "pair_metadata.tsv.gz", sep="\t", low_memory=False, dtype={"haplotype": str})
    p00 = pm.loc[pm["haplotype"] == "00"].sort_values("embedding_row").reset_index(drop=True)
    zs = {}
    for h in ("00", "10", "01", "11"):
        fn = pm.loc[pm["haplotype"] == h, "embedding_file"].iloc[0]
        zs[h] = np.load(emb_dir / fn).astype(np.float64)
    return p00[["pair_id", "group_id", "fold"]].copy(), zs, "s2f"


# ---------------------------------------------------------------------------
# Dataset runners
# ---------------------------------------------------------------------------

def run_abell(args: argparse.Namespace) -> list[dict]:
    emb_dir = resolve_embedding_dir(args.probing_root, args.model, "abell", args.layer, args.embedding_dir)
    s_v102_candidates = [
        args.repo_root / "paper/linear_probing/labels/abell_single_labels.v1.0.2.tsv.gz",
        args.probing_root / "labels/abell_single_labels.v1.0.2.tsv.gz",
    ]
    s_v102_path = next((p for p in s_v102_candidates if p.exists()), None)
    if s_v102_path is None:
        raise FileNotFoundError(f"Could not find abell_single_labels.v1.0.2.tsv.gz in {s_v102_candidates}")

    s_v102 = pd.read_csv(s_v102_path, sep="\t", low_memory=False)
    p_tab = pd.read_csv(args.repo_root / "data/harmonized/abell_pair_level_table.hg38.tsv.gz", sep="\t", low_memory=False)
    p_bench = pd.read_csv(args.repo_root / "data/benchmark/abell_pairs.tsv.gz", sep="\t", low_memory=False)

    p_tab["pair_id_s2f"] = p_tab["chrom1"] + ":" + p_tab["pos1"].astype(str) + "_" + p_tab["chrom2"] + ":" + p_tab["pos2"].astype(str)
    p_tab["pair_id_glm"] = [stable_pair_id("abell", v1, v2) for v1, v2 in zip(p_tab["variant1"], p_tab["variant2"])]
    qc_set = set(s_v102.loc[s_v102["qc_pass"].astype(bool), "variant_id"])
    p_tab["both_qc"] = p_tab["variant1"].isin(qc_set) & p_tab["variant2"].isin(qc_set)
    bench_keys = set(zip(p_bench["variant1"], p_bench["variant2"]))
    p_tab["in_common1673"] = np.array(
        [((v1, v2) in bench_keys or (v2, v1) in bench_keys) for v1, v2 in zip(p_tab["variant1"], p_tab["variant2"])],
        dtype=bool,
    )

    sm, sx = load_single_embeddings(emb_dir)
    m = sm.merge(
        s_v102[["variant_id", "experimental_effect", "qc_pass", "group_id", "fold"]],
        on="variant_id", how="inner", suffixes=("_m", ""),
    )
    m = m.loc[m["qc_pass"].astype(bool) & m["experimental_effect"].notna()].reset_index(drop=True)
    Xs = np.asarray(sx[m["global_row"].to_numpy()], dtype=np.float64)
    ys = m["experimental_effect"].to_numpy(dtype=np.float64)
    gs = m["group_id"].to_numpy(dtype=str)
    fs = m["fold"].to_numpy(dtype=int)

    p00, zs, id_kind = load_pair_embeddings(emb_dir)
    join_col = "pair_id_s2f" if id_kind == "s2f" else "pair_id_glm"
    pinfo = p00.merge(
        p_tab[[join_col, "variant1", "variant2", "activity_joint", "mpra_epsilon", "both_qc", "in_common1673"]],
        left_on="pair_id", right_on=join_col, how="left",
    )

    both_qc = pinfo["both_qc"].fillna(False).to_numpy(dtype=bool)
    in_1673 = pinfo["in_common1673"].fillna(False).to_numpy(dtype=bool)
    p_fold = pinfo["fold"].to_numpy(dtype=int)
    p_grp = pinfo["group_id"].to_numpy(dtype=str)
    y_joint = pinfo["activity_joint"].to_numpy(dtype=np.float64)
    y_eps = pinfo["mpra_epsilon"].to_numpy(dtype=np.float64)
    X_eval_eps = zs["11"] - zs["10"] - zs["01"] + zs["00"]

    # Precompute outer-fold single-variant inner caches & 0% alphas once across all modes
    t_prep = time.time()
    single_caches, alphas0 = {}, {}
    for f in range(5):
        tr_s = fs != f
        single_caches[f] = build_single_inner_cache(Xs[tr_s], ys[tr_s], gs[tr_s], f)
        alphas0[f] = select_alpha_inner_parallel(Xs[tr_s], ys[tr_s], None, None, None, single_caches[f], workers=args.workers)
    print(f"[ABELL:{args.model}] Prepared single-only caches & 0% alphas in {time.time()-t_prep:.1f}s: {alphas0}", flush=True)

    rows = []
    for mode in args.modes:
        t0 = time.time()
        X_p_feat = (zs["11"] - zs["00"]) if mode == "joint" else X_eval_eps
        y_p_tgt = y_joint if mode == "joint" else y_eps

        perm_by_fold = {}
        for f in range(5):
            cand = np.flatnonzero((p_fold != f) & both_qc & np.isfinite(y_p_tgt))
            perm_by_fold[f] = np.random.default_rng(SEED + 2000 + f).permutation(cand)

        fracs = [1.0] if mode == "epsilon_only" else TRAIN_FRACS
        preds_by_pct = {}
        for frac in fracs:
            pct = PCT_LABELS[frac]
            pred = np.full(len(pinfo), np.nan, dtype=np.float64)
            for f in range(5):
                tr_s = fs != f
                te = p_fold == f
                perm = perm_by_fold[f]
                n_take = int(round(frac * len(perm)))
                take = perm[:n_take]
                if mode == "epsilon_only":
                    a = select_alpha_pairs_only(X_p_feat[take], y_p_tgt[take], p_grp[take], f, workers=args.workers)
                    st = suff_stats(X_p_feat[take], y_p_tgt[take])
                elif n_take == 0:
                    a = alphas0[f]
                    st = single_caches[f]["tot_stats"]
                else:
                    if args.fixed_alpha:
                        a = alphas0[f]
                    else:
                        a = select_alpha_inner_parallel(
                            Xs[tr_s], ys[tr_s], X_p_feat[take], y_p_tgt[take], p_grp[take],
                            single_caches[f], workers=args.workers,
                        )
                    st = add_stats(single_caches[f]["tot_stats"], suff_stats(X_p_feat[take], y_p_tgt[take]))
                _, sd, Gs, Xyc, _ = standardized_gram_from_stats(st)
                w = solve_ridge_from_gram(Gs, Xyc, a)
                pred[te] = (X_eval_eps[te] / sd) @ w
            preds_by_pct[pct] = pred

        for subset_name, mask in [("probing_qc", both_qc), ("common_1673", in_1673)]:
            n_eval = int(mask.sum())
            n_loci = int(pinfo.loc[mask, "group_id"].nunique())
            rec = {
                "dataset": "abell",
                "subset": subset_name,
                "model": args.model,
                "layer": args.layer or "",
                "mode": mode,
                "reselect_alpha": not args.fixed_alpha,
                "n_pairs": n_eval,
                "n_loci": n_loci,
                "elapsed_s": round(time.time() - t0, 1),
            }
            for pct, p in preds_by_pct.items():
                rec[f"rho_{pct}"] = float(spearmanr(y_eps[mask], p[mask]).statistic)
            if 0 in preds_by_pct and 80 in preds_by_pct:
                d, lo, hi = paired_locus_bootstrap_ci(
                    y_eps[mask], preds_by_pct[0][mask], preds_by_pct[80][mask], p_grp[mask], n_boot=args.n_boot
                )
                rec["delta_80_0"] = d
                rec["ci_lo"] = lo
                rec["ci_hi"] = hi
            rows.append(rec)
            if subset_name == "probing_qc":
                s_vals = " ".join(f"{pct}%={rec[f'rho_{pct}']:+.4f}" for pct in preds_by_pct)
                s_del = f"  Δ={rec['delta_80_0']:+.4f} [{rec['ci_lo']:+.4f},{rec['ci_hi']:+.4f}]" if "delta_80_0" in rec else ""
                print(f"[ABELL:{args.model:11s}] {mode:12s} ({rec['elapsed_s']}s, n={n_eval}/{n_loci} loci): {s_vals}{s_del}", flush=True)

        # Persist out-of-fold predictions for 0% and 80% (joint mode)
        if mode == "joint" and args.out_dir is not None:
            out_pred = pinfo.loc[both_qc, ["pair_id", "variant1", "variant2", "group_id", "fold", "mpra_epsilon", "in_common1673"]].copy()
            for pct, p in preds_by_pct.items():
                out_pred[f"eps_pred_{pct}pct"] = p[both_qc]
            out_pred.to_csv(args.out_dir / f"oof_abell_{args.model}_joint.tsv.gz", sep="\t", index=False, compression="gzip")

    return rows


def run_siraj(args: argparse.Namespace) -> list[dict]:
    emb_dir = resolve_embedding_dir(args.probing_root, args.model, "siraj", args.layer, args.embedding_dir)
    s_lab = pd.read_csv(
        args.probing_root / "labels/siraj_single_labels.tsv.gz", sep="\t",
        usecols=["variant_id", "cell_type", "experimental_effect", "qc_pass", "group_id", "fold"],
        low_memory=False,
    )
    p_harm = pd.read_csv(
        args.repo_root / "data/harmonized/siraj_pair_level_table.hg38.tsv.gz", sep="\t",
        usecols=["chrom1", "pos1", "chrom2", "pos2", "variant1", "variant2", "cell_type",
                 "activity_refref", "activity_altref", "activity_refalt", "activity_altalt", "mpra_epsilon"],
        low_memory=False,
    )
    p_harm["cell_type_norm"] = p_harm["cell_type"].replace(CELL_ALIASES)
    p_harm["pair_id_s2f"] = p_harm["chrom1"] + ":" + p_harm["pos1"].astype(str) + "_" + p_harm["chrom2"] + ":" + p_harm["pos2"].astype(str) + "_" + p_harm["cell_type"]
    p_harm["pair_id_glm"] = [stable_pair_id("siraj", v1, v2) for v1, v2 in zip(p_harm["variant1"], p_harm["variant2"])]
    p_harm["y_joint"] = p_harm["activity_altalt"] - p_harm["activity_refref"]
    p_harm["y_eps_act"] = p_harm["activity_altalt"] - p_harm["activity_altref"] - p_harm["activity_refalt"] + p_harm["activity_refref"]

    p_bench = pd.read_csv(args.repo_root / "data/benchmark/siraj_pairs.tsv.gz", sep="\t", low_memory=False)
    t2_bench = p_bench[p_bench["t2_target"].notna()].copy()
    t2_key_to_target = {(r.variant1, r.variant2, r.cell_type): float(r.t2_target) for r in t2_bench.itertuples(index=False)}
    t2_key_to_group = {(r.variant1, r.variant2, r.cell_type): str(r.locus_group) for r in t2_bench.itertuples(index=False)}

    sm, sx = load_single_embeddings(emb_dir)
    ct_col = "cell_type_if_relevant" if "cell_type_if_relevant" in sm.columns else "cell_type"
    has_cell_type = ct_col in sm.columns and sm[ct_col].notna().any()
    if has_cell_type:
        sm["cell_type_norm"] = sm[ct_col].replace(CELL_ALIASES)
        m = sm.merge(
            s_lab, left_on=["variant_id", "cell_type_norm"], right_on=["variant_id", "cell_type"],
            how="inner", suffixes=("_m", ""),
        )
    else:
        m = sm.merge(s_lab, on="variant_id", how="inner", suffixes=("_m", ""))
        m["cell_type_norm"] = m["cell_type"].replace(CELL_ALIASES)
    m = m.loc[m["qc_pass"].astype(bool) & m["experimental_effect"].notna()].reset_index(drop=True)

    p00, zs, id_kind = load_pair_embeddings(emb_dir)
    if id_kind == "s2f":
        pinfo = p00.merge(p_harm, left_on="pair_id", right_on="pair_id_s2f", how="left")
        row_indices = np.arange(len(pinfo))
    else:
        # gLM pair embeddings have 1 row per coordinate pair; expand to pair x cell_type rows
        p00_idx = p00.copy()
        p00_idx["emb_idx"] = np.arange(len(p00_idx))
        pinfo = p_harm.merge(p00_idx, left_on="pair_id_glm", right_on="pair_id", how="inner")
        row_indices = pinfo["emb_idx"].to_numpy(dtype=int)

    pinfo["t2_target"] = [t2_key_to_target.get((v1, v2, c), np.nan) for v1, v2, c in zip(pinfo["variant1"], pinfo["variant2"], pinfo["cell_type_norm"])]
    pinfo["t2_group"] = [t2_key_to_group.get((v1, v2, c), "") for v1, v2, c in zip(pinfo["variant1"], pinfo["variant2"], pinfo["cell_type_norm"])]

    X_eval_eps_base = zs["11"] - zs["10"] - zs["01"] + zs["00"]
    X_joint_base = zs["11"] - zs["00"]

    # Process cell-type by cell-type so we only hold one cell type's single-variant matrix in RAM at a time!
    preds_by_mode = {}
    macro_sum_by_mode = {}
    macro_cnt_by_mode = {}
    n_unique_pairs = len(p00)
    p00_fold = p00["fold"].to_numpy(dtype=int)
    for mode in args.modes:
        fracs = [1.0] if mode in ("epsilon_only", "epsilon_official_only") else TRAIN_FRACS
        preds_by_mode[mode] = {PCT_LABELS[fr]: np.full(len(pinfo), np.nan, dtype=np.float64) for fr in fracs}
        if id_kind == "glm":
            macro_sum_by_mode[mode] = {PCT_LABELS[fr]: np.zeros(n_unique_pairs, dtype=np.float64) for fr in fracs}
            macro_cnt_by_mode[mode] = {PCT_LABELS[fr]: np.zeros(n_unique_pairs, dtype=np.int32) for fr in fracs}

    t_all = time.time()
    p_fold = pinfo["fold"].to_numpy(dtype=int)
    p_grp = pinfo["group_id"].to_numpy(dtype=str)

    for cell in sorted(m["cell_type_norm"].unique()):
        t_cell = time.time()
        mc = m.loc[m["cell_type_norm"] == cell]
        Xc = np.asarray(sx[mc["global_row"].to_numpy()], dtype=np.float64)
        yc = mc["experimental_effect"].to_numpy(dtype=np.float64)
        gc = mc["group_id"].to_numpy(dtype=str)
        fc = mc["fold"].to_numpy(dtype=int)

        # Build single-variant caches & 0% alphas once per cell type
        single_caches, alphas0 = {}, {}
        for f in range(5):
            tr_s = fc != f
            single_caches[f] = build_single_inner_cache(Xc[tr_s], yc[tr_s], gc[tr_s], f)
            alphas0[f] = select_alpha_inner_parallel(Xc[tr_s], yc[tr_s], None, None, None, single_caches[f], workers=args.workers)

        p_cell_mask = (pinfo["cell_type_norm"].to_numpy() == cell)

        for mode in args.modes:
            if mode == "joint":
                y_p_tgt = pinfo["y_joint"].to_numpy(dtype=np.float64)
                X_p_base = X_joint_base
            elif mode in ("epsilon", "epsilon_only"):
                y_p_tgt = pinfo["y_eps_act"].to_numpy(dtype=np.float64)
                X_p_base = X_eval_eps_base
            elif mode == "epsilon_official_only":
                y_p_tgt = pinfo["mpra_epsilon"].to_numpy(dtype=np.float64)
                X_p_base = X_eval_eps_base
            else:
                raise ValueError(mode)

            perm_by_fold = {}
            for f in range(5):
                cand = np.flatnonzero(p_cell_mask & (p_fold != f) & np.isfinite(y_p_tgt))
                perm_by_fold[f] = np.random.default_rng(SEED + 2000 + f).permutation(cand)

            fracs = [1.0] if mode in ("epsilon_only", "epsilon_official_only") else TRAIN_FRACS
            for frac in fracs:
                pct = PCT_LABELS[frac]
                for f in range(5):
                    tr_s = fc != f
                    te = p_cell_mask & (p_fold == f)
                    if te.sum() == 0:
                        continue
                    perm = perm_by_fold[f]
                    n_take = int(round(frac * len(perm)))
                    take = perm[:n_take]
                    if mode in ("epsilon_only", "epsilon_official_only"):
                        if len(take) < 10:
                            continue
                        Xp_take = X_p_base[row_indices[take]]
                        a = select_alpha_pairs_only(Xp_take, y_p_tgt[take], p_grp[take], f, workers=args.workers)
                        st = suff_stats(Xp_take, y_p_tgt[take])
                    elif n_take == 0:
                        a = alphas0[f]
                        st = single_caches[f]["tot_stats"]
                    else:
                        Xp_take = X_p_base[row_indices[take]]
                        if args.fixed_alpha:
                            a = alphas0[f]
                        else:
                            a = select_alpha_inner_parallel(
                                Xc[tr_s], yc[tr_s], Xp_take, y_p_tgt[take], p_grp[take],
                                single_caches[f], workers=args.workers,
                            )
                        st = add_stats(single_caches[f]["tot_stats"], suff_stats(Xp_take, y_p_tgt[take]))
                    _, sd, Gs, Xyc, _ = standardized_gram_from_stats(st)
                    w = solve_ridge_from_gram(Gs, Xyc, a)
                    preds_by_mode[mode][pct][te] = (X_eval_eps_base[row_indices[te]] / sd) @ w
                    if id_kind == "glm":
                        u_te = p00_fold == f
                        if u_te.any():
                            macro_sum_by_mode[mode][pct][u_te] += (X_eval_eps_base[u_te] / sd) @ w
                            macro_cnt_by_mode[mode][pct][u_te] += 1

        print(f"[SIRAJ:{args.model:11s}] finished cell={cell:7s} (n_single={len(Xc):6d}) in {time.time()-t_cell:.1f}s", flush=True)

    t2_mask = pinfo["t2_target"].notna().to_numpy()
    y_t2 = pinfo.loc[t2_mask, "t2_target"].to_numpy(dtype=np.float64)
    g_t2 = pinfo.loc[t2_mask, "t2_group"].to_numpy(dtype=str)

    rows = []
    for mode in args.modes:
        preds_by_pct = preds_by_mode[mode]
        rec = {
            "dataset": "siraj",
            "subset": "t2_143",
            "model": args.model,
            "layer": args.layer or "",
            "mode": mode,
            "reselect_alpha": not args.fixed_alpha,
            "n_pairs": int(t2_mask.sum()),
            "n_loci": int(len(np.unique(g_t2))),
            "elapsed_s": round(time.time() - t_all, 1),
        }
        for pct, p in preds_by_pct.items():
            ok = t2_mask & np.isfinite(p)
            rec[f"rho_{pct}"] = float(spearmanr(pinfo.loc[ok, "t2_target"], p[ok]).statistic) if ok.sum() >= 3 else float("nan")
        if 0 in preds_by_pct and 80 in preds_by_pct:
            d, lo, hi = paired_locus_bootstrap_ci(
                y_t2, preds_by_pct[0][t2_mask], preds_by_pct[80][t2_mask], g_t2, n_boot=args.n_boot
            )
            rec["delta_80_0"] = d
            rec["ci_lo"] = lo
            rec["ci_hi"] = hi
        rows.append(rec)
        s_vals = " ".join(f"{pct}%={rec[f'rho_{pct}']:+.4f}" for pct in preds_by_pct)
        s_del = f"  Δ={rec['delta_80_0']:+.4f} [{rec['ci_lo']:+.4f},{rec['ci_hi']:+.4f}]" if "delta_80_0" in rec else ""
        print(f"[SIRAJ:{args.model:11s}] {mode:21s} (n={rec['n_pairs']}/{rec['n_loci']} loci): {s_vals}{s_del}", flush=True)

        if mode == "joint" and args.out_dir is not None:
            out_pred = pinfo.loc[t2_mask, ["pair_id", "variant1", "variant2", "cell_type_norm", "t2_group", "fold", "t2_target"]].copy()
            for pct, p in preds_by_pct.items():
                out_pred[f"eps_pred_{pct}pct"] = p[t2_mask]
            if id_kind == "glm":
                for pct in preds_by_pct:
                    cnt = macro_cnt_by_mode[mode][pct]
                    m_vec = np.where(cnt > 0, macro_sum_by_mode[mode][pct] / np.maximum(cnt, 1), np.nan)
                    out_pred[f"eps_pred_macro5_{pct}pct"] = m_vec[row_indices[t2_mask]]
            out_pred.to_csv(args.out_dir / f"oof_siraj_{args.model}_joint.tsv.gz", sep="\t", index=False, compression="gzip")

        # For gLMs, also report the 5-cell macro-averaged probe evaluation matching
        # paper/linear_probing/scripts/run_pair_transfer.py and predictions/siraj_pairs.tsv.gz.
        if id_kind == "glm":
            macro_preds_by_pct = {}
            for pct in preds_by_pct:
                cnt = macro_cnt_by_mode[mode][pct]
                m_vec = np.where(cnt > 0, macro_sum_by_mode[mode][pct] / np.maximum(cnt, 1), np.nan)
                macro_preds_by_pct[pct] = m_vec[row_indices]
            rec_m = {
                "dataset": "siraj",
                "subset": "t2_143_macro5",
                "model": args.model,
                "layer": args.layer or "",
                "mode": mode,
                "reselect_alpha": not args.fixed_alpha,
                "n_pairs": int(t2_mask.sum()),
                "n_loci": int(len(np.unique(g_t2))),
                "elapsed_s": round(time.time() - t_all, 1),
            }
            for pct, p in macro_preds_by_pct.items():
                ok = t2_mask & np.isfinite(p)
                rec_m[f"rho_{pct}"] = float(spearmanr(pinfo.loc[ok, "t2_target"], p[ok]).statistic) if ok.sum() >= 3 else float("nan")
            if 0 in macro_preds_by_pct and 80 in macro_preds_by_pct:
                ok = t2_mask & np.isfinite(macro_preds_by_pct[0]) & np.isfinite(macro_preds_by_pct[80])
                d, lo, hi = paired_locus_bootstrap_ci(
                    pinfo.loc[ok, "t2_target"].to_numpy(dtype=np.float64),
                    macro_preds_by_pct[0][ok], macro_preds_by_pct[80][ok],
                    pinfo.loc[ok, "t2_group"].to_numpy(dtype=str), n_boot=args.n_boot,
                )
                rec_m["delta_80_0"] = d
                rec_m["ci_lo"] = lo
                rec_m["ci_hi"] = hi
            rows.append(rec_m)
            s_vals = " ".join(f"{pct}%={rec_m[f'rho_{pct}']:+.4f}" for pct in macro_preds_by_pct)
            s_del = f"  Δ={rec_m['delta_80_0']:+.4f} [{rec_m['ci_lo']:+.4f},{rec_m['ci_hi']:+.4f}]" if "delta_80_0" in rec_m else ""
            print(f"[SIRAJ:{args.model:11s}] {mode:21s} [macro5] (n={rec_m['n_pairs']}/{rec_m['n_loci']} loci): {s_vals}{s_del}", flush=True)

    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["siraj", "abell"])
    ap.add_argument("--model", required=True, choices=["enformer", "borzoi", "alphagenome", "nt", "evo2"])
    ap.add_argument("--layer", default=None, help="gLM layer name (e.g. layer_15, layer_7, blocks.4)")
    ap.add_argument("--probing-root", type=Path, default=Path(os.environ.get("PROBING_ROOT", ".")))
    ap.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    ap.add_argument("--embedding-dir", type=Path, default=None, help="Optional explicit embedding directory override")
    ap.add_argument("--modes", nargs="+", default=["joint", "epsilon", "epsilon_only"],
                    choices=["joint", "epsilon", "epsilon_only", "epsilon_official_only"])
    ap.add_argument("--fixed-alpha", action="store_true", help="Reuse outer-fold 0%% alpha instead of re-selecting via inner CV")
    ap.add_argument("--workers", type=int, default=8, help="Thread workers for parallel inner-CV Cholesky solves")
    ap.add_argument("--n-boot", type=int, default=2000, help="Locus-cluster bootstrap resamples for 80%% - 0%% CI")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    verify_solver_equivalence()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = run_abell(args) if args.dataset == "abell" else run_siraj(args)
    stem = f"summary_{args.dataset}_{args.model}" + (f"_{args.layer}" if args.layer else "")
    pd.DataFrame(rows).to_csv(args.out_dir / f"{stem}.tsv", sep="\t", index=False)
    (args.out_dir / f"{stem}.json").write_text(json.dumps(rows, indent=2))
    print(f"Wrote {args.out_dir / (stem + '.tsv')}", flush=True)


if __name__ == "__main__":
    main()
