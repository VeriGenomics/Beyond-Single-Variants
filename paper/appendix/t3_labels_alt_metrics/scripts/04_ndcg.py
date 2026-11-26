#!/usr/bin/env python3
"""Appendix A4 / F.4: do ranking metrics other than Spearman (NDCG, NDCG@100) change the picture?

NDCG = DCG / ideal DCG with linear gain and log2 discounts; tied scores share the mean discount (sklearn convention).
NDCG has a non-zero chance level, so every value is reported with its closed-form random-ranking expectation and as
chance-normalised nNDCG = (NDCG - E_random) / (1 - E_random)  (0 = random order, 1 = ideal order).

T3 (Siraj 2,164 / Abell 1,673 pairs, paper scores = max |I_model| over cells):
    relevance (a) binary official label, (b) graded: pair max |eps| (Siraj primary meta, benchmark cells).
    + precision@100.  CIs: 1,000 locus-group cluster bootstraps.
T2 (Siraj 143 official pairs, paper inputs via 22_combined_pairwise_scatter.build_rows, sign-harmonised eps):
    signed: rank by predicted eps, relevance = percentile rank of measured eps ("top" = most amplifying);
    "bottom": rank by -pred, relevance = 1 - percentile; two-tailed = mean of the two; magnitude: |pred| vs |eps|.
T4 (GEUVADIS, 300 genes x 421 individuals, same data as Fig. 6 / t4_personal_genomes):
    per gene, rank individuals by P_full and by P_add; relevance = percentile rank of observed expression
    (also bottom tail, two-tailed, and binary top-10% expressers). Per model: median NDCG_full, NDCG_add,
    median delta (full - add), % genes delta > 0, Wilcoxon signed-rank p, gene-bootstrap CI of the median delta,
    and Spearman(delta NDCG, delta rho) across genes.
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
from scipy.stats import rankdata, spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_gk import MODELS, PREDICTORS, ci, ndcg, ndcg_random, norm_ndcg  # noqa: E402

D = (_PT / "t3_labels_alt_metrics")
R = D / "results"
FIG = Path(str(_PROJECT_ROOT / "paper_outputs"))
T4DIR = Path(str(_PT / "t4_personal_genomes"))
K = 100
N_BOOT = 1000


def pct(x):
    x = np.asarray(x, float)
    return (rankdata(x) - 1) / (len(x) - 1)


def t3() -> None:
    rows = []
    for ds in ["siraj", "abell"]:
        f = R / ("siraj_pair_strata.tsv" if ds == "siraj" else "t3_pair_scores_abell.tsv")
        P = pd.read_csv(f, sep="\t")
        rels = {"binary official label": P["label"].astype(float).to_numpy()}
        if ds == "siraj":
            rels["graded max |eps| (all pairs)"] = P["max_absbeta"].to_numpy()
        codes, uq = pd.factorize(P["locus_group"])
        members = [np.flatnonzero(codes == i) for i in range(len(uq))]
        rng = np.random.default_rng(11)
        boots = [np.concatenate([members[i] for i in rng.integers(0, len(uq), len(uq))]) for _ in range(N_BOOT)]
        for rname, rel in rels.items():
            for k in (None, K):
                rnd = ndcg_random(rel, k)
                for r in ("zs", "lp"):
                    for p in PREDICTORS:
                        s = P[f"{r}_{p}"].to_numpy()
                        v = ndcg(rel, s, k)
                        bs = [norm_ndcg(ndcg(rel[b], s[b], k), ndcg_random(rel[b], k)) for b in boots]
                        lo, hi = ci(bs)
                        row = dict(task="T3", dataset=ds, relevance=rname, k="all" if k is None else k, readout=r, predictor=p,
                                   n=len(rel), ndcg=v, random_expectation=rnd, ndcg_norm=norm_ndcg(v, rnd), norm_ci_lo=lo, norm_ci_hi=hi)
                        if rname.startswith("binary") and k is not None:
                            top = np.argsort(-s, kind="mergesort")[:k]
                            row["precision_at_k"] = rel[top].mean()
                            row["prevalence"] = rel.mean()
                        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(R / "ndcg_t3.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 300):
        print(out.round(3).to_string(index=False))


def t2() -> None:
    sys.path.insert(0, str((_PAPER / "analysis" / "scripts")))
    spec = importlib.util.spec_from_file_location("m22", (_PAPER / "analysis" / "scripts") / "22_combined_pairwise_scatter.py")
    m22 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m22)
    _, _, _, row3, row4 = m22.build_rows()
    t1 = pd.read_csv(FIG / "tables" / "table1_siraj.tsv", sep="\t").set_index("metric")
    sets = {}
    for m in MODELS:
        sets[("zs", m)] = (row3[m]["I_exp_fallback"].to_numpy(float), row3[m]["prediction"].to_numpy(float))
        sets[("lp", m)] = (row4[m]["epsilon_exp"].to_numpy(float), row4[m]["epsilon_pred"].to_numpy(float))
    src = row3[MODELS[0]][["variant1", "variant2", "I_exp_fallback"]]
    folds = m22.load_variant_folds("siraj")
    y = src["I_exp_fallback"].to_numpy(float)
    sets[("zs", "distance")] = (y, m22.distance_score(src["variant1"], src["variant2"]))
    sets[("lp", "distance")] = (y, m22.distance_oof_prediction(src, "I_exp_fallback", folds))
    rows = []
    for (r, p), (yy, s) in sets.items():
        rho = spearmanr(yy, s)[0]
        col = f"{'zero_shot' if r == 'zs' else 'linear_probe'}:{p}"
        assert abs(rho - t1.loc["T2 interaction rho", col]) < 1e-9, (r, p, rho)
        variants = {"top (amplifying)": (pct(yy), s), "bottom (dampening)": (1 - pct(yy), -s),
                    "magnitude |eps|": (np.abs(yy), np.abs(s))}
        for k in (None, K, 20):
            vals = {}
            for vname, (rel, sc) in variants.items():
                v, rnd = ndcg(rel, sc, k), ndcg_random(rel, k)
                vals[vname] = (v, rnd)
                rows.append(dict(task="T2", readout=r, predictor=p, n=len(yy), k="all" if k is None else k, variant=vname,
                                 ndcg=v, random_expectation=rnd, ndcg_norm=norm_ndcg(v, rnd), spearman_paper=rho))
            v2 = np.mean([vals["top (amplifying)"][0], vals["bottom (dampening)"][0]])
            r2 = np.mean([vals["top (amplifying)"][1], vals["bottom (dampening)"][1]])
            rows.append(dict(task="T2", readout=r, predictor=p, n=len(yy), k="all" if k is None else k, variant="two-tailed",
                             ndcg=v2, random_expectation=r2, ndcg_norm=norm_ndcg(v2, r2), spearman_paper=rho))
    out = pd.DataFrame(rows)
    out.to_csv(R / "ndcg_t2.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 300):
        print(out[out.variant.isin(["top (amplifying)", "two-tailed", "magnitude |eps|"])].round(3).to_string(index=False))


def t4() -> None:
    sys.path.insert(0, str((_PAPER / "appendix" / "t4_personal_genomes" / "common")))
    import t4_data  # noqa: E402
    d = t4_data.load()
    G, N = d.y.shape
    print(f"T4: {G} genes x {N} individuals")
    summ = pd.read_csv(Path(str(_PROJECT_ROOT / "sasse2023_fig1c_reproduction/pilot_results/final/all5_gene_summary.tsv")), sep="\t")
    per_gene = []
    for m in MODELS:
        for g in range(G):
            y = d.y[g]
            rels = {"top (high expressers)": (pct(y), 1), "bottom (low expressers)": (1 - pct(y), -1),
                    "binary top-10% expressers": ((y >= np.quantile(y, 0.9)).astype(float), 1)}
            rec = dict(model=m, gene_id=d.genes["gene_id"].iloc[g],
                       rho_full=spearmanr(d.full[m][g], y)[0], rho_add=spearmanr(d.add[m][g], y)[0])
            for rname, (rel, sign) in rels.items():
                for k in (None, K):
                    kk = "all" if k is None else k
                    rnd = ndcg_random(rel, k)
                    for which, P in (("full", d.full[m][g]), ("add", d.add[m][g])):
                        rec[f"{rname}|{kk}|{which}"] = norm_ndcg(ndcg(rel, sign * P, k), rnd)
                        rec[f"{rname}|{kk}|{which}|raw"] = ndcg(rel, sign * P, k)
                    rec[f"{rname}|{kk}|random"] = rnd
            per_gene.append(rec)
    pg = pd.DataFrame(per_gene)
    # two-tailed (mean of top and bottom, normalised)
    for kk in ("all", K):
        for which in ("full", "add"):
            pg[f"two-tailed|{kk}|{which}"] = 0.5 * (pg[f"top (high expressers)|{kk}|{which}"] + pg[f"bottom (low expressers)|{kk}|{which}"])
    pg["delta_rho"] = pg["rho_full"] - pg["rho_add"]
    chk = pg.merge(summ[["model", "gene_id", "delta_rho"]].drop_duplicates(["model", "gene_id"]), on=["model", "gene_id"], suffixes=("", "_paper"))
    assert np.allclose(chk["delta_rho"], chk["delta_rho_paper"], atol=1e-9), "delta rho does not reproduce the paper"
    pg.to_csv(R / "ndcg_t4_per_gene.tsv.gz", sep="\t", index=False)
    rows = []
    rng = np.random.default_rng(5)
    for m in MODELS:
        x = pg[pg.model == m]
        for rname in ["top (high expressers)", "bottom (low expressers)", "two-tailed", "binary top-10% expressers"]:
            for kk in ("all", K):
                f, a = x[f"{rname}|{kk}|full"].to_numpy(), x[f"{rname}|{kk}|add"].to_numpy()
                dlt = f - a
                bs = [np.median(dlt[rng.integers(0, len(dlt), len(dlt))]) for _ in range(2000)]
                lo, hi = ci(bs)
                nz = dlt[dlt != 0]
                rows.append(dict(task="T4", model=m, relevance=rname, k=kk, n_genes=len(dlt),
                                 median_nndcg_full=np.median(f), median_nndcg_add=np.median(a),
                                 frac_genes_full_below_random=float((f < 0).mean()),
                                 median_delta=np.median(dlt), delta_ci_lo=lo, delta_ci_hi=hi,
                                 mean_delta=dlt.mean(), pct_genes_delta_gt0=100 * float((dlt > 0).mean()),
                                 pct_genes_delta_eq0=100 * float((dlt == 0).mean()),
                                 wilcoxon_p=float(wilcoxon(nz).pvalue) if len(nz) > 10 else np.nan,
                                 spearman_delta_vs_delta_rho=spearmanr(dlt, x["delta_rho"])[0],
                                 median_rho_full=x["rho_full"].median(), median_delta_rho=x["delta_rho"].median(),
                                 pct_genes_delta_rho_gt0=100 * float((x["delta_rho"] > 0).mean())))
    out = pd.DataFrame(rows)
    out.to_csv(R / "ndcg_t4_summary.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 300):
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    which = sys.argv[1:] or ["t3", "t2", "t4"]
    for w in which:
        {"t3": t3, "t2": t2, "t4": t4}[w]()
