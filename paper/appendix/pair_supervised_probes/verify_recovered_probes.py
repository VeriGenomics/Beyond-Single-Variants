#!/usr/bin/env python3
"""Reproducible verification checks for Appendix C.3 / Table C3 pair-supervised probes.

Produces three aggregate, licence-safe summary tables (no per-pair Abell ground-truth values):
  1. abell_intersection_1752_summary.tsv
       Uniform 5-model Abell intersection (1,752 QC-passed SNV-SNV pairs / 304 loci) with
       0..80% Spearman rho and 2,000-resample paired locus-cluster bootstrap 95% CIs.
  2. baseline_0pct_crosscheck.tsv
       Cross-check of recovered 0% single-only out-of-fold predictions against released
       predictions/{siraj,abell}_pairs.tsv.gz across all 5 models on both datasets
       (including both cell-specific and 5-cell macro-averaged gLM evaluations on Siraj).
  3. float32_vs_float64_check.tsv (optional, when --probing-root is provided)
       Verifies that applying canonical float32 StandardScaler.transform separately to each
       haplotype reproduces released AlphaGenome predictions to ~1e-10, isolating the small
       +0.0021 Siraj / +0.0068 Abell offset to float32 cancellation on near-constant channels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = SCRIPT_DIR.parents[2]

import sys
sys.path.insert(0, str(SCRIPT_DIR))
import run_pair_supervised_probe as psp  # noqa: E402

MODELS = ["enformer", "borzoi", "alphagenome", "nt", "evo2"]
PCTS = [0, 4, 8, 16, 40, 64, 80]


def check_abell_intersection_1752(oof_dir: Path, n_boot: int) -> pd.DataFrame:
    dfs = {}
    for m in MODELS:
        p = oof_dir / f"oof_abell_{m}_joint.tsv.gz"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}; run run_pair_supervised_probe.py --dataset abell --model {m}")
        dfs[m] = pd.read_csv(p, sep="\t")

    common = set.intersection(*[set(zip(d["variant1"], d["variant2"])) for d in dfs.values()])
    rows = []
    for m in MODELS:
        d = dfs[m]
        mask = np.array([(v1, v2) in common for v1, v2 in zip(d["variant1"], d["variant2"])], dtype=bool)
        sub = d.loc[mask].reset_index(drop=True)
        y = sub["mpra_epsilon"].to_numpy(dtype=np.float64)
        g = sub["group_id"].to_numpy(dtype=str)
        rec = {
            "dataset": "abell",
            "subset": "intersection_5model_1752",
            "model": m,
            "mode": "joint",
            "n_pairs": int(len(sub)),
            "n_loci": int(sub["group_id"].nunique()),
        }
        for pct in PCTS:
            rec[f"rho_{pct}"] = float(spearmanr(y, sub[f"eps_pred_{pct}pct"]).statistic)
        delta, lo, hi = psp.paired_locus_bootstrap_ci(
            y, sub["eps_pred_0pct"].to_numpy(dtype=np.float64),
            sub["eps_pred_80pct"].to_numpy(dtype=np.float64), g, n_boot=n_boot,
        )
        rec["delta_80_0"] = delta
        rec["ci_lo"] = lo
        rec["ci_hi"] = hi
        rows.append(rec)
    return pd.DataFrame(rows)


def check_baseline_0pct(oof_dir: Path, pred_dir: Path) -> pd.DataFrame:
    rel_siraj = pd.read_csv(pred_dir / "siraj_pairs.tsv.gz", sep="\t", low_memory=False)
    rel_abell = pd.read_csv(pred_dir / "abell_pairs.tsv.gz", sep="\t", low_memory=False)
    rows = []

    # Siraj (143 T2 pairs)
    for m in MODELS:
        p = oof_dir / f"oof_siraj_{m}_joint.tsv.gz"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}; run run_pair_supervised_probe.py --dataset siraj --model {m}")
        oof = pd.read_csv(p, sep="\t")
        rel_col = f"{m}_linear_probe"
        merged = oof.merge(
            rel_siraj[["variant1", "variant2", "cell_type", rel_col]],
            left_on=["variant1", "variant2", "cell_type_norm"],
            right_on=["variant1", "variant2", "cell_type"],
            how="inner",
        )
        scopes = [("cell_specific", "eps_pred_0pct")]
        if "eps_pred_macro5_0pct" in merged.columns:
            scopes.append(("macro5", "eps_pred_macro5_0pct"))
        for scope, col in scopes:
            valid = merged[col].notna() & merged[rel_col].notna() & merged["t2_target"].notna()
            sub = merged.loc[valid]
            a = sub[col].to_numpy(dtype=np.float64)
            b = sub[rel_col].to_numpy(dtype=np.float64)
            y = sub["t2_target"].to_numpy(dtype=np.float64)
            diff = np.abs(a - b)
            rows.append({
                "dataset": "siraj",
                "model": m,
                "eval_scope": scope,
                "n_matched": int(len(sub)),
                "pearson_r": float(pearsonr(a, b)[0]),
                "spearman_r": float(spearmanr(a, b).statistic),
                "max_abs_diff": float(diff.max()),
                "median_abs_diff": float(np.median(diff)),
                "released_t2_rho": float(spearmanr(y, b).statistic),
                "recovered_0pct_t2_rho": float(spearmanr(y, a).statistic),
            })

    # Abell (1,673 common-set pairs)
    for m in MODELS:
        p = oof_dir / f"oof_abell_{m}_joint.tsv.gz"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}; run run_pair_supervised_probe.py --dataset abell --model {m}")
        oof = pd.read_csv(p, sep="\t")
        rel_col = f"{m}_linear_probe"
        merged = oof.merge(
            rel_abell[["variant1", "variant2", rel_col]],
            on=["variant1", "variant2"],
            how="inner",
        )
        valid = merged["eps_pred_0pct"].notna() & merged[rel_col].notna() & merged["mpra_epsilon"].notna()
        sub = merged.loc[valid]
        a = sub["eps_pred_0pct"].to_numpy(dtype=np.float64)
        b = sub[rel_col].to_numpy(dtype=np.float64)
        y = sub["mpra_epsilon"].to_numpy(dtype=np.float64)
        diff = np.abs(a - b)
        rows.append({
            "dataset": "abell",
            "model": m,
            "eval_scope": "common_1673",
            "n_matched": int(len(sub)),
            "pearson_r": float(pearsonr(a, b)[0]),
            "spearman_r": float(spearmanr(a, b).statistic),
            "max_abs_diff": float(diff.max()),
            "median_abs_diff": float(np.median(diff)),
            "released_t2_rho": float(spearmanr(y, b).statistic),
            "recovered_0pct_t2_rho": float(spearmanr(y, a).statistic),
        })

    return pd.DataFrame(rows)


def check_float32_vs_float64(probing_root: Path, repo_root: Path, pred_dir: Path, workers: int) -> pd.DataFrame:
    """Compare canonical float32 per-haplotype StandardScaler.transform vs exact float64 contrast
    on AlphaGenome (Siraj & Abell), quantifying near-constant channel cancellation."""
    rows = []

    # 1. AlphaGenome Siraj
    emb_dir = probing_root / "embeddings/alphagenome/siraj"
    if emb_dir.exists():
        s_lab = pd.read_csv(
            probing_root / "labels/siraj_single_labels.tsv.gz", sep="\t",
            usecols=["variant_id", "cell_type", "experimental_effect", "qc_pass", "group_id", "fold"],
            low_memory=False,
        )
        p_harm = pd.read_csv(
            repo_root / "data/harmonized/siraj_pair_level_table.hg38.tsv.gz", sep="\t",
            usecols=["chrom1", "pos1", "chrom2", "pos2", "variant1", "variant2", "cell_type"],
            low_memory=False,
        )
        p_harm["cell_type_norm"] = p_harm["cell_type"].replace(psp.CELL_ALIASES)
        p_harm["pair_id_s2f"] = p_harm["chrom1"] + ":" + p_harm["pos1"].astype(str) + "_" + p_harm["chrom2"] + ":" + p_harm["pos2"].astype(str) + "_" + p_harm["cell_type"]
        p_bench = pd.read_csv(repo_root / "data/benchmark/siraj_pairs.tsv.gz", sep="\t", low_memory=False)
        t2_map = {(r.variant1, r.variant2, r.cell_type): float(r.t2_target) for r in p_bench[p_bench["t2_target"].notna()].itertuples(index=False)}
        rel = pd.read_csv(pred_dir / "siraj_pairs.tsv.gz", sep="\t", usecols=["variant1", "variant2", "cell_type", "alphagenome_linear_probe"])
        rel_map = {(r.variant1, r.variant2, r.cell_type): float(r.alphagenome_linear_probe) for r in rel.itertuples(index=False)}

        sm, sx = psp.load_single_embeddings(emb_dir)
        sm["cell_type_norm"] = sm["cell_type_if_relevant"].replace(psp.CELL_ALIASES)
        m = sm.merge(s_lab, left_on=["variant_id", "cell_type_norm"], right_on=["variant_id", "cell_type"], how="inner", suffixes=("_m", ""))
        m = m.loc[m["qc_pass"].astype(bool) & m["experimental_effect"].notna()].reset_index(drop=True)

        pm = pd.read_csv(emb_dir / "pair_metadata.tsv.gz", sep="\t", low_memory=False, dtype={"haplotype": str})
        p00 = pm.loc[pm["haplotype"] == "00"].sort_values("embedding_row").reset_index(drop=True)
        zs_f32 = {h: np.load(emb_dir / pm.loc[pm["haplotype"] == h, "embedding_file"].iloc[0]).astype(np.float32) for h in ("00", "10", "01", "11")}
        zs_f64 = {h: zs_f32[h].astype(np.float64) for h in ("00", "10", "01", "11")}
        pinfo = p00[["pair_id", "group_id", "fold"]].merge(p_harm, left_on="pair_id", right_on="pair_id_s2f", how="left")
        pinfo["t2_target"] = [t2_map.get((v1, v2, c), np.nan) for v1, v2, c in zip(pinfo["variant1"], pinfo["variant2"], pinfo["cell_type_norm"])]
        pinfo["released"] = [rel_map.get((v1, v2, c), np.nan) for v1, v2, c in zip(pinfo["variant1"], pinfo["variant2"], pinfo["cell_type_norm"])]

        pred_f32 = np.full(len(pinfo), np.nan, dtype=np.float64)
        pred_f64 = np.full(len(pinfo), np.nan, dtype=np.float64)
        near_const_counts = []
        for cell in sorted(m["cell_type_norm"].unique()):
            mc = m.loc[m["cell_type_norm"] == cell]
            Xc = np.asarray(sx[mc["global_row"].to_numpy()], dtype=np.float64)
            yc = mc["experimental_effect"].to_numpy(dtype=np.float64)
            gc = mc["group_id"].to_numpy(dtype=str)
            fc = mc["fold"].to_numpy(dtype=int)
            p_cell = pinfo["cell_type_norm"].to_numpy() == cell
            for f in range(5):
                tr_s = fc != f
                te = p_cell & (pinfo["fold"].to_numpy() == f)
                if not te.any():
                    continue
                cache = psp.build_single_inner_cache(Xc[tr_s], yc[tr_s], gc[tr_s], f)
                alpha = psp.select_alpha_inner_parallel(Xc[tr_s], yc[tr_s], None, None, None, cache, workers=workers)
                sc = StandardScaler().fit(Xc[tr_s])
                near_const_counts.append(int((sc.scale_ < 1e-6).sum()))
                reg = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky").fit(sc.transform(Xc[tr_s]), yc[tr_s])
                # Canonical float32 path (score_haplotypes on float32 arrays)
                f00 = reg.predict(sc.transform(zs_f32["00"][te]))
                f10 = reg.predict(sc.transform(zs_f32["10"][te]))
                f01 = reg.predict(sc.transform(zs_f32["01"][te]))
                f11 = reg.predict(sc.transform(zs_f32["11"][te]))
                pred_f32[te] = f11 - f10 - f01 + f00
                # Exact float64 contrast
                d64 = zs_f64["11"][te] - zs_f64["10"][te] - zs_f64["01"][te] + zs_f64["00"][te]
                pred_f64[te] = (d64 / sc.scale_) @ reg.coef_

        ok = pinfo["t2_target"].notna().to_numpy() & pinfo["released"].notna().to_numpy()
        y = pinfo.loc[ok, "t2_target"].to_numpy()
        r = pinfo.loc[ok, "released"].to_numpy()
        rows.append({
            "dataset": "siraj",
            "model": "alphagenome",
            "n_matched": int(ok.sum()),
            "near_const_channels_min": int(min(near_const_counts)),
            "near_const_channels_max": int(max(near_const_counts)),
            "max_abs_diff_f32_vs_released": float(np.max(np.abs(pred_f32[ok] - r))),
            "max_abs_diff_f64_vs_released": float(np.max(np.abs(pred_f64[ok] - r))),
            "t2_rho_released": float(spearmanr(y, r).statistic),
            "t2_rho_f32": float(spearmanr(y, pred_f32[ok]).statistic),
            "t2_rho_f64": float(spearmanr(y, pred_f64[ok]).statistic),
        })

    # 2. AlphaGenome Abell
    emb_dir = probing_root / "embeddings/alphagenome/abell"
    if emb_dir.exists():
        s_v102 = pd.read_csv(repo_root / "paper/linear_probing/labels/abell_single_labels.v1.0.2.tsv.gz", sep="\t", low_memory=False)
        p_tab = pd.read_csv(repo_root / "data/harmonized/abell_pair_level_table.hg38.tsv.gz", sep="\t", low_memory=False)
        p_tab["pair_id_s2f"] = p_tab["chrom1"] + ":" + p_tab["pos1"].astype(str) + "_" + p_tab["chrom2"] + ":" + p_tab["pos2"].astype(str)
        rel = pd.read_csv(pred_dir / "abell_pairs.tsv.gz", sep="\t", usecols=["variant1", "variant2", "alphagenome_linear_probe"])
        rel_map = {(r.variant1, r.variant2): float(r.alphagenome_linear_probe) for r in rel.itertuples(index=False)}

        sm, sx = psp.load_single_embeddings(emb_dir)
        m = sm.merge(s_v102[["variant_id", "experimental_effect", "qc_pass", "group_id", "fold"]], on="variant_id", how="inner", suffixes=("_m", ""))
        m = m.loc[m["qc_pass"].astype(bool) & m["experimental_effect"].notna()].reset_index(drop=True)
        Xs = np.asarray(sx[m["global_row"].to_numpy()], dtype=np.float64)
        ys = m["experimental_effect"].to_numpy(dtype=np.float64)
        gs = m["group_id"].to_numpy(dtype=str)
        fs = m["fold"].to_numpy(dtype=int)

        pm = pd.read_csv(emb_dir / "pair_metadata.tsv.gz", sep="\t", low_memory=False, dtype={"haplotype": str})
        p00 = pm.loc[pm["haplotype"] == "00"].sort_values("embedding_row").reset_index(drop=True)
        zs_f32 = {h: np.load(emb_dir / pm.loc[pm["haplotype"] == h, "embedding_file"].iloc[0]).astype(np.float32) for h in ("00", "10", "01", "11")}
        zs_f64 = {h: zs_f32[h].astype(np.float64) for h in ("00", "10", "01", "11")}
        pinfo = p00[["pair_id", "group_id", "fold"]].merge(p_tab[["pair_id_s2f", "variant1", "variant2", "mpra_epsilon"]], left_on="pair_id", right_on="pair_id_s2f", how="left")
        pinfo["released"] = [rel_map.get((v1, v2), np.nan) for v1, v2 in zip(pinfo["variant1"], pinfo["variant2"])]

        pred_f32 = np.full(len(pinfo), np.nan, dtype=np.float64)
        pred_f64 = np.full(len(pinfo), np.nan, dtype=np.float64)
        near_const_counts = []
        for f in range(5):
            tr_s = fs != f
            te = pinfo["fold"].to_numpy() == f
            cache = psp.build_single_inner_cache(Xs[tr_s], ys[tr_s], gs[tr_s], f)
            alpha = psp.select_alpha_inner_parallel(Xs[tr_s], ys[tr_s], None, None, None, cache, workers=workers)
            sc = StandardScaler().fit(Xs[tr_s])
            near_const_counts.append(int((sc.scale_ < 1e-6).sum()))
            reg = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky").fit(sc.transform(Xs[tr_s]), ys[tr_s])
            f00 = reg.predict(sc.transform(zs_f32["00"][te]))
            f10 = reg.predict(sc.transform(zs_f32["10"][te]))
            f01 = reg.predict(sc.transform(zs_f32["01"][te]))
            f11 = reg.predict(sc.transform(zs_f32["11"][te]))
            pred_f32[te] = f11 - f10 - f01 + f00
            d64 = zs_f64["11"][te] - zs_f64["10"][te] - zs_f64["01"][te] + zs_f64["00"][te]
            pred_f64[te] = (d64 / sc.scale_) @ reg.coef_

        ok = pinfo["mpra_epsilon"].notna().to_numpy() & pinfo["released"].notna().to_numpy()
        y = pinfo.loc[ok, "mpra_epsilon"].to_numpy()
        r = pinfo.loc[ok, "released"].to_numpy()
        rows.append({
            "dataset": "abell",
            "model": "alphagenome",
            "n_matched": int(ok.sum()),
            "near_const_channels_min": int(min(near_const_counts)),
            "near_const_channels_max": int(max(near_const_counts)),
            "max_abs_diff_f32_vs_released": float(np.max(np.abs(pred_f32[ok] - r))),
            "max_abs_diff_f64_vs_released": float(np.max(np.abs(pred_f64[ok] - r))),
            "t2_rho_released": float(spearmanr(y, r).statistic),
            "t2_rho_f32": float(spearmanr(y, pred_f32[ok]).statistic),
            "t2_rho_f64": float(spearmanr(y, pred_f64[ok]).statistic),
        })

    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof-dir", type=Path, required=True, help="Directory with oof_{siraj,abell}_<model>_joint.tsv.gz")
    ap.add_argument("--predictions-dir", type=Path, default=DEFAULT_REPO_ROOT / "predictions")
    ap.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    ap.add_argument("--probing-root", type=Path, default=None, help="Optional: also run float32 vs float64 AlphaGenome check")
    ap.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "results")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df_inter = check_abell_intersection_1752(args.oof_dir, n_boot=args.n_boot)
    p1 = args.out_dir / "abell_intersection_1752_summary.tsv"
    df_inter.to_csv(p1, sep="\t", index=False)
    print(f"=== {p1.name} ===")
    print(df_inter.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    df_base = check_baseline_0pct(args.oof_dir, args.predictions_dir)
    p2 = args.out_dir / "baseline_0pct_crosscheck.tsv"
    df_base.to_csv(p2, sep="\t", index=False)
    print(f"\n=== {p2.name} ===")
    print(df_base.to_string(index=False))

    if args.probing_root is not None:
        df_f32 = check_float32_vs_float64(args.probing_root, args.repo_root, args.predictions_dir, workers=args.workers)
        p3 = args.out_dir / "float32_vs_float64_check.tsv"
        df_f32.to_csv(p3, sep="\t", index=False)
        print(f"\n=== {p3.name} ===")
        print(df_f32.to_string(index=False))


if __name__ == "__main__":
    main()
