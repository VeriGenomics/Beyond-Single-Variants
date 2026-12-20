#!/usr/bin/env python3
"""Table A3 / F4: additional metrics (Siraj, Table 1 sets, zero-shot + linear probe):

T1/T2  signed Pearson r (keeps direction)             -- does the linear correspondence match Spearman?
T1/T2  NDCG@100: rank by |predicted effect|, relevance = |measured effect|  -- are large effects found first?
T3     precision@k, recall@k (tie-aware) with AUROC/AP -- how many top candidates are real, how many positives found?
T4     per-gene Pearson r_full - r_add (alongside the paper's Spearman), paired 95% CIs:
       across genes (bootstrap of median / mean delta) and within gene (individual bootstrap -> #genes whose CI excludes 0)

CIs: locus-group cluster bootstrap (T1: 1,000 for Pearson via cluster sufficient statistics, 200 for NDCG;
T2/T3: 1,000); paired model - 1/distance differences for T2/T3. Every Spearman reproduces Table 1 (asserted).
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_gk import MODELS, PREDICTORS, auroc, ci, hits_at_k, ndcg, ndcg_random, norm_ndcg  # noqa: E402

D = (_PT / "t3_labels_alt_metrics")
R = D / "results"
FIG = Path(str(_PROJECT_ROOT / "paper_outputs"))
FOLDS = Path(str(_PAPER / "linear_probing/splits"))
T4DIR = Path(str(_PT / "t4_personal_genomes"))
sys.path.insert(0, str((_PAPER / "analysis" / "scripts")))
T1TAB = pd.read_csv(FIG / "tables" / "table1_siraj.tsv", sep="\t").set_index("metric")


def load(name, fn):
    spec = importlib.util.spec_from_file_location(name, (_PAPER / "analysis" / "scripts") / fn)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def col(r, p):
    return f"{'zero_shot' if r == 'zs' else 'linear_probe'}:{p}"


def cluster_boot_index(groups, n_boot, seed):
    codes, uq = pd.factorize(pd.Series(groups))
    order = np.argsort(codes, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(codes, minlength=len(uq)))]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, len(uq), len(uq))
        yield np.concatenate([order[starts[i]:starts[i + 1]] for i in pick])


def pearson_cluster_ci(x, y, groups, n_boot=1000, seed=1):
    codes, uq = pd.factorize(pd.Series(groups))
    G = len(uq)
    S = np.vstack([np.bincount(codes, weights=v, minlength=G) for v in (np.ones_like(x), x, y, x * x, y * y, x * y)])
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        c = np.bincount(rng.integers(0, G, G), minlength=G)
        n, sx, sy, sxx, syy, sxy = S @ c
        cov = sxy - sx * sy / n
        out.append(cov / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n)))
    return ci(out)


# --------------------------------------------------------------------------- T1
def t1():
    m32 = load("m32", "32_table1.py")
    from common_sets import TRACK_MODELS, glm_probe_layer, load_sv_set
    from common import SHARE, normalize_cell_type_column
    sv = load_sv_set("siraj")
    single = m32.primary.read_single_balanced(m32.primary.SINGLE_FILES["siraj"], "siraj", 500_000)
    single["variant_key"] = single["variant_id"].astype(str).str.rsplit("|", n=1).str[-1].str.replace(">", ":", regex=False)
    single = normalize_cell_type_column(single)
    folds = pd.read_csv(FOLDS / "siraj_probe_folds.tsv", sep="\t")
    sv["locus_group"] = sv["variant_key"].map(dict(zip(folds["variant_id"], folds["locus_group"])))
    assert sv["locus_group"].notna().all()
    rows = []
    for model in MODELS:
        if model in TRACK_MODELS:
            p = single[single["model"] == model][["variant_key", "cell_type", "primary_score"]].rename(columns={"primary_score": "zs"})
            m = sv.merge(p.drop_duplicates(["variant_key", "cell_type"]), on=["variant_key", "cell_type"], how="left")
        else:
            p = m32.fixed.load_sequence_only_predictions_corrected("siraj", model).rename(columns={"prediction": "zs"})
            m = sv.merge(p, on="variant_key", how="left")
        lp = pd.read_csv(SHARE / "single_variant/linear_probing/siraj" / model / "prediction_unique.tsv.gz", sep="\t",
                         usecols=["layer", "variant_id", "cell_type", "y_pred"])
        if model not in TRACK_MODELS:
            lp = lp[lp["layer"] == glm_probe_layer("siraj", model)]
        lp = normalize_cell_type_column(lp).rename(columns={"variant_id": "variant_key", "y_pred": "lp"})
        m = m.merge(lp[["variant_key", "cell_type", "lp"]].drop_duplicates(["variant_key", "cell_type"]), on=["variant_key", "cell_type"], how="left")
        assert not m[["zs", "lp"]].isna().any().any()
        for subset, mm in [("all variants", m), ("emVar subset", m[m["is_sig"]])]:
            y = mm["experimental_effect"].to_numpy(float)
            g = mm["locus_group"].to_numpy()
            for r in ("zs", "lp"):
                s = mm[r].to_numpy(float)
                rho = spearmanr(y, s)[0]
                ref = T1TAB.loc[f"T1 rho, {subset}", col(r, model)]
                assert abs(rho - ref) < 1e-9, (model, subset, r, rho, ref)
                pr = pearsonr(y, s)[0]
                plo, phi = pearson_cluster_ci(s, y, g)
                rel, sc = np.abs(y), np.abs(s)
                v, rnd = ndcg(rel, sc, 100), ndcg_random(rel, 100)
                bs = [norm_ndcg(ndcg(rel[b], sc[b], 100), ndcg_random(rel[b], 100)) for b in cluster_boot_index(g, 200, 3)]
                nlo, nhi = ci(bs)
                rows.append(dict(task="T1", subset=subset, readout=r, predictor=model, n=len(y), spearman_paper=rho,
                                 pearson=pr, pearson_ci_lo=plo, pearson_ci_hi=phi, ndcg100=v, ndcg100_random=rnd,
                                 nndcg100=norm_ndcg(v, rnd), nndcg100_ci_lo=nlo, nndcg100_ci_hi=nhi))
                print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(R / "extra_metrics_t1.tsv", sep="\t", index=False)


# --------------------------------------------------------------------------- T2
def t2():
    m22 = load("m22", "22_combined_pairwise_scatter.py")
    _, _, _, row3, row4 = m22.build_rows()
    folds = pd.read_csv(FOLDS / "siraj_probe_folds.tsv", sep="\t")
    lg = dict(zip(folds["variant_id"], folds["locus_group"]))
    src = row3[MODELS[0]][["variant1", "variant2", "I_exp_fallback"]].reset_index(drop=True)
    y0 = src["I_exp_fallback"].to_numpy(float)
    sets = {}
    for m in MODELS:
        a, b = row3[m], row4[m]
        assert np.allclose(a["I_exp_fallback"].to_numpy(float), y0)  # same pair order across zero-shot models
        sets[("zs", m)] = a["prediction"].to_numpy(float)
        sets[("lp", m)] = (b, b["epsilon_exp"].to_numpy(float), b["epsilon_pred"].to_numpy(float))
    sets[("zs", "distance")] = m22.distance_score(src["variant1"], src["variant2"])
    sets[("lp", "distance")] = m22.distance_oof_prediction(src, "I_exp_fallback", m22.load_variant_folds("siraj"))
    groups_zs = src["variant1"].map(lg).to_numpy()
    assert pd.notna(groups_zs).all()

    def metr(y, s):
        return {"pearson": pearsonr(y, s)[0], "spearman": spearmanr(y, s)[0],
                "nndcg@100 |pred| vs |eps|": norm_ndcg(ndcg(np.abs(y), np.abs(s), 100), ndcg_random(np.abs(y), 100)),
                "nndcg@20 |pred| vs |eps|": norm_ndcg(ndcg(np.abs(y), np.abs(s), 20), ndcg_random(np.abs(y), 20))}
    boots = list(cluster_boot_index(groups_zs, 1000, 5))
    rows = []
    for r in ("zs", "lp"):
        # LP rows are keyed separately; align them to the zero-shot pair order for paired differences
        key0 = ["|".join(sorted(t)) for t in zip(src["variant1"], src["variant2"])]
        vals = {}
        for p in PREDICTORS:
            if r == "lp" and p != "distance":
                b, yy, ss = sets[(r, p)]
                kk = ["|".join(sorted(t)) for t in zip(b["variant1"], b["variant2"])]
                if kk != key0:
                    pos = pd.Series(range(len(kk)), index=kk)
                    idx = pos.reindex(key0).to_numpy()
                    assert not pd.isna(idx).any(), "LP pair set differs from the zero-shot T2 set"
                    yy, ss = yy[idx.astype(int)], ss[idx.astype(int)]
                y = yy
            else:
                y, ss = y0, sets[(r, p)]
            vals[p] = (y, ss)
        dist_bs = [metr(vals["distance"][0][bi], vals["distance"][1][bi]) for bi in boots]
        for p in PREDICTORS:
            y, s = vals[p]
            pt = metr(y, s)
            assert abs(pt["spearman"] - T1TAB.loc["T2 interaction rho", col(r, p)]) < 1e-9, (r, p)
            bs = [metr(y[bi], s[bi]) for bi in boots]
            dpt = metr(*vals["distance"])
            for k in pt:
                arr = np.array([x[k] for x in bs])
                lo, hi = ci(arr)
                dlo, dhi = ci(arr - np.array([x[k] for x in dist_bs]))
                rows.append(dict(task="T2", readout=r, predictor=p, n=len(y), metric=k, value=pt[k], ci_lo=lo, ci_hi=hi,
                                 minus_distance=pt[k] - dpt[k], md_ci_lo=dlo, md_ci_hi=dhi))
    out = pd.DataFrame(rows)
    out.to_csv(R / "extra_metrics_t2.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(out.round(3).to_string(index=False))


# --------------------------------------------------------------------------- T3
def t3():
    rows = []
    for ds, ks in [("siraj", (50, 100, 143, 200, 500)), ("abell", (19, 50, 100, 200))]:
        P = pd.read_csv(R / f"t3_pair_scores_{ds}.tsv", sep="\t")
        y = P["label"].to_numpy(bool)
        boots = list(cluster_boot_index(P["locus_group"].to_numpy(), 1000, 9))

        def metr(yy, s):
            from sklearn.metrics import average_precision_score
            out = {"auroc": auroc(yy, s), "ap": average_precision_score(yy, s)}
            for k in ks:
                h = hits_at_k(yy, s, k)
                out[f"precision@{k}"] = h / k
                out[f"recall@{k}"] = h / yy.sum()
            return out
        for r in ("zs", "lp"):
            sd = P[f"{r}_distance"].to_numpy()
            dpt = metr(y, sd)
            dbs = [metr(y[b], sd[b]) for b in boots]
            for p in PREDICTORS:
                s = P[f"{r}_{p}"].to_numpy()
                pt = metr(y, s)
                bs = [metr(y[b], s[b]) for b in boots] if p != "distance" else dbs
                for k in pt:
                    arr = np.array([x[k] for x in bs])
                    lo, hi = ci(arr)
                    dlo, dhi = ci(arr - np.array([x[k] for x in dbs]))
                    rows.append(dict(task="T3", dataset=ds, readout=r, predictor=p, n=len(y), n_pos=int(y.sum()), metric=k,
                                     value=pt[k], ci_lo=lo, ci_hi=hi, minus_distance=pt[k] - dpt[k], md_ci_lo=dlo, md_ci_hi=dhi))
    out = pd.DataFrame(rows)
    out.to_csv(R / "extra_metrics_t3.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print(out[out.dataset == "siraj"].round(3).to_string(index=False))


# --------------------------------------------------------------------------- T4
def rowcorr(a, b):
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def t4():
    sys.path.insert(0, str((_PAPER / "appendix" / "t4_personal_genomes" / "common")))
    import t4_data  # noqa: E402
    d = t4_data.load()
    G, N = d.y.shape
    summ = pd.read_csv(Path(str(_PROJECT_ROOT / "sasse2023_fig1c_reproduction/pilot_results/final/all5_gene_summary.tsv")), sep="\t")
    rng = np.random.default_rng(17)
    B = 1000
    IDX = rng.integers(0, N, size=(B, N))
    per, rows = [], []
    for m in MODELS:
        F, A, Y = d.full[m], d.add[m], d.y
        r_full, r_add = rowcorr(F, Y), rowcorr(A, Y)
        s_full = np.array([spearmanr(F[g], Y[g])[0] for g in range(G)])
        s_add = np.array([spearmanr(A[g], Y[g])[0] for g in range(G)])
        dp, ds = r_full - r_add, s_full - s_add
        ref = summ[summ.model == m].drop_duplicates("gene_id").set_index("gene_id")["delta_rho"].reindex(d.genes["gene_id"]).to_numpy()
        assert np.allclose(ds, ref, atol=1e-9), f"{m}: Spearman delta does not reproduce the paper"
        # within-gene paired CI of r_full - r_add (individual bootstrap)
        lo_g, hi_g = np.empty(G), np.empty(G)
        for g in range(G):
            f, a, y = F[g][IDX], A[g][IDX], Y[g][IDX]
            db = rowcorr(f, y) - rowcorr(a, y)
            lo_g[g], hi_g[g] = np.nanpercentile(db, 2.5), np.nanpercentile(db, 97.5)
        for g in range(G):
            per.append(dict(model=m, gene_id=d.genes["gene_id"].iloc[g], pearson_full=r_full[g], pearson_add=r_add[g],
                            delta_pearson=dp[g], delta_pearson_ci_lo=lo_g[g], delta_pearson_ci_hi=hi_g[g],
                            spearman_full=s_full[g], spearman_add=s_add[g], delta_spearman=ds[g]))
        for name, dl, full in [("Pearson", dp, r_full), ("Spearman (paper)", ds, s_full)]:
            med_bs = [np.median(dl[rng.integers(0, G, G)]) for _ in range(2000)]
            mean_bs = [np.mean(dl[rng.integers(0, G, G)]) for _ in range(2000)]
            nz = dl[np.abs(dl) > 0]
            row = dict(task="T4", model=m, metric=name, n_genes=G, median_r_full=np.median(full),
                       pct_genes_r_full_neg=100 * float((full < 0).mean()),
                       median_delta=np.median(dl), median_delta_ci_lo=ci(med_bs)[0], median_delta_ci_hi=ci(med_bs)[1],
                       mean_delta=dl.mean(), mean_delta_ci_lo=ci(mean_bs)[0], mean_delta_ci_hi=ci(mean_bs)[1],
                       pct_genes_delta_gt0=100 * float((dl > 0).mean()),
                       wilcoxon_p=float(wilcoxon(nz).pvalue) if len(nz) > 10 else np.nan)
            if name == "Pearson":
                row["n_genes_ci_above0"] = int((lo_g > 0).sum())
                row["n_genes_ci_below0"] = int((hi_g < 0).sum())
                row["expected_each_side_null"] = 0.025 * G
                row["corr_delta_pearson_vs_delta_spearman"] = spearmanr(dp, ds)[0]
            rows.append(row)
    pd.DataFrame(per).to_csv(R / "extra_metrics_t4_per_gene.tsv.gz", sep="\t", index=False)
    out = pd.DataFrame(rows)
    out.to_csv(R / "extra_metrics_t4.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    for w in (sys.argv[1:] or ["t2", "t3", "t4", "t1"]):
        {"t1": t1, "t2": t2, "t3": t3, "t4": t4}[w]()
