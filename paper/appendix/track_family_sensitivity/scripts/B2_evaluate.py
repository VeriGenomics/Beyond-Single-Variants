#!/usr/bin/env python3
"""Track-family sensitivity of T1 / T2 / T3 (Enformer, Borzoi, AlphaGenome; zero-shot).

Families (prespecified, modality-level equal weights; mean of available modality means within a family):
  acc   Accessibility (DNase/ATAC)              his  Histone (H3K)
  tx    Transcription = mean(CAGE, RNA available) cage CAGE only (secondary)   rna RNA only (secondary)
  acc_his  0.5 acc + 0.5 his  (= the paper's original T1/T2 score)
  acc_tx   0.5 acc + 0.5 tx
  all4     equal-weight mean of available {acc, his, cage, rna} (secondary)
  orig_t3  the paper's original T3 score: median predicted epsilon over all selected tracks
Evaluation units are the paper's canonical sets; T2 uses the corrected (ref/alt) Siraj epsilon.
Primary comparisons use, per model x task, the units where acc, his, tx, acc_his, acc_tx and all4 are all
available (identical units across those families); cage/rna-only use their own available units (flagged).
CIs: 2,000 locus-group cluster bootstrap resamples (pooled; paired differences on the same resamples);
1,000 resamples for the per-cell-type results (Table E2).
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

R = (_PT / "track_family_sensitivity")
ROOT = R.parent
W = _PROJECT_ROOT
FIG = W / "paper_outputs"
MODELS = ["enformer", "borzoi", "alphagenome"]
PRIMARY = ["acc", "his", "tx", "acc_his", "acc_tx", "all4"]
SECONDARY = ["cage", "rna"]
LABEL = {"acc": "Accessibility (DNase/ATAC)", "his": "Histone (H3K)", "tx": "Transcription (CAGE+RNA)", "cage": "CAGE only",
         "rna": "RNA only", "acc_his": "Accessibility+Histone (= original T1/T2)", "acc_tx": "Accessibility+Transcription",
         "all4": "All four modalities", "orig_t3": "Original T3 (median, all selected tracks)"}
SEED = 20261108
CT = {"HEPG2": "HepG2", "SKNSH": "SK-N-SH"}


def add_families(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    for c in ["acc", "his", "cage", "rna"]:
        if c not in d:
            d[c] = np.nan
    d["tx"] = d[["cage", "rna"]].mean(axis=1, skipna=True)
    d["acc_his"] = 0.5 * (d["acc"] + d["his"])
    d["acc_tx"] = 0.5 * (d["acc"] + d["tx"])
    d["all4"] = d[["acc", "his", "cage", "rna"]].mean(axis=1, skipna=True)
    d.loc[d[["acc", "his"]].isna().any(axis=1), "all4"] = np.nan  # require the two core modalities
    return d


def spearman_w(x, y, idx):
    return spearmanr(x[idx], y[idx])[0]


def metric(kind, y, s, idx=None):
    if idx is not None:
        y, s = y[idx], s[idx]
    if kind == "spearman":
        return spearmanr(s, y)[0]
    if kind == "pearson":
        return pearsonr(s, y)[0]
    if kind == "auroc":
        return roc_auc_score(y, s)
    if kind == "ap":
        return average_precision_score(y, s)
    raise ValueError(kind)


def evaluate(task, ds, model, units, ycol, groups, fams, kinds, rng, n_boot, cell_col=None):
    """units: one row per evaluation unit with family columns. Returns metric rows and paired-difference rows."""
    rows, diffs = [], []
    common = units.dropna(subset=[f for f in fams if f in PRIMARY or f == "orig_t3"])
    codes = pd.factorize(common[groups])[0]
    C = codes.max() + 1 if len(common) else 0
    y = common[ycol].to_numpy(float)
    boots = []
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, C, C), minlength=C)[codes]
        idx = np.repeat(np.arange(len(common)), w)
        if kinds[0] in ("auroc", "ap") and (y[idx].min() == y[idx].max()):
            continue
        boots.append({(f, k): metric(k, y, common[f].to_numpy(float), idx) for f in fams if f in common for k in kinds})
    B = pd.DataFrame(boots)
    for f in fams:
        for k in kinds:
            val = metric(k, y, common[f].to_numpy(float))
            lo, hi = np.percentile(B[(f, k)], [2.5, 97.5])
            rows.append({"task": task, "dataset": ds, "model": model, "family": f, "family_label": LABEL[f], "metric": k,
                         "value": val, "ci_lo": lo, "ci_hi": hi, "n_units": len(common), "n_locus_groups": int(C), "unit_set": "common (identical across primary families)"})
    orig = "orig_t3" if "orig_t3" in fams else "acc_his"
    pairs = [("acc", "tx"), (orig, "tx")] + [(orig, f) for f in fams if f not in (orig, "tx")]
    for a, b in pairs:
        for k in kinds:
            d = B[(a, k)] - B[(b, k)]
            val = metric(k, y, common[a].to_numpy(float)) - metric(k, y, common[b].to_numpy(float))
            diffs.append({"task": task, "dataset": ds, "model": model, "comparison": f"{LABEL[a]} - {LABEL[b]}", "metric": k,
                          "difference": val, "ci_lo": np.percentile(d, 2.5), "ci_hi": np.percentile(d, 97.5),
                          "p_two_sided_boot": float(2 * min((d <= 0).mean(), (d >= 0).mean())), "n_units": len(common)})
    # secondary families on their own available units
    for f in SECONDARY:
        sub = units.dropna(subset=[f])
        if len(sub) < 10 or (kinds[0] in ("auroc", "ap") and sub[ycol].nunique() < 2):
            for k in kinds:
                rows.append({"task": task, "dataset": ds, "model": model, "family": f, "family_label": LABEL[f], "metric": k,
                             "value": np.nan, "n_units": len(sub), "unit_set": "UNAVAILABLE (no tracks of this modality for these units)"})
            continue
        cs = pd.factorize(sub[groups])[0]
        Cs = cs.max() + 1
        ys, ss = sub[ycol].to_numpy(float), sub[f].to_numpy(float)
        bb = {k: [] for k in kinds}
        for b in range(n_boot):
            w = np.bincount(rng.integers(0, Cs, Cs), minlength=Cs)[cs]
            idx = np.repeat(np.arange(len(sub)), w)
            if kinds[0] in ("auroc", "ap") and ys[idx].min() == ys[idx].max():
                continue
            for k in kinds:
                bb[k].append(metric(k, ys, ss, idx))
        for k in kinds:
            rows.append({"task": task, "dataset": ds, "model": model, "family": f, "family_label": LABEL[f], "metric": k,
                         "value": metric(k, ys, ss), "ci_lo": np.percentile(bb[k], 2.5), "ci_hi": np.percentile(bb[k], 97.5),
                         "n_units": len(sub), "n_locus_groups": int(Cs), "unit_set": "own available units (secondary)",
                         "cell_types": ",".join(sorted(sub[cell_col].unique())) if cell_col else ""})
    # availability record for primary families
    for f in fams:
        rows.append({"task": task, "dataset": ds, "model": model, "family": f, "family_label": LABEL[f], "metric": "n_available_units",
                     "value": int(units[f].notna().sum()), "n_units": len(units), "unit_set": "availability"})
    return rows, diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    res = R / "results"
    T1 = pd.read_csv(FIG / "tables/table1_siraj.tsv", sep="\t").set_index("metric")
    TA2 = pd.read_csv(FIG / "tables/table_a2.tsv", sep="\t")
    LAB = {"enformer": "Enformer", "borzoi": "Borzoi", "alphagenome": "AlphaGenome"}
    rows, diffs, checks, percell = [], [], [], []

    def check(name, got, ref, tol=1e-9):
        ok = bool(np.isclose(got, ref, atol=tol))
        checks.append({"check": name, "got": got, "reference": ref, "match": ok})
        print(("REPRODUCED " if ok else "MISMATCH ") + f"{name}: {got:.4f} vs {ref:.4f}", flush=True)

    for ds in ["siraj", "abell"]:
        pf = add_families(pd.read_csv(res / f"B1_pair_families_{ds}.tsv.gz", sep="\t"))
        pf["orig_t3"] = pf["median_predicted_epsilon"]
        sf = add_families(pd.read_csv(res / f"B1_single_families_{ds}.tsv.gz", sep="\t"))
        folds = pd.read_csv(_PAPER / f"linear_probing/splits/{ds}_probe_folds.tsv", sep="\t")
        lg = dict(zip(folds["variant_id"], folds["locus_group"]))
        pairs = pd.read_csv(FIG / f"tables/common_sets/{ds}_pairs.tsv", sep="\t")
        pairs["cell_type"] = pairs["cell_type"].replace(CT)
        pairs["locus_group"] = pairs["variant1"].map(lg)
        pairs["pkey"] = [tuple(sorted(t)) for t in zip(pairs["variant1"], pairs["variant2"])]
        svs = pd.read_csv(FIG / f"tables/common_sets/{ds}_single_variant.tsv", sep="\t")
        svs["cell_type"] = svs["cell_type"].replace(CT)
        svs["locus_group"] = svs["variant_key"].map(lg)
        if ds == "siraj":
            gt = pd.read_csv(ROOT / "pair_haplotype/zero_shot/siraj/ground_truth/siraj_pair_level_table.hg38.tsv", sep="\t", low_memory=False)
            gt["cell_type"] = gt["cell_type"].replace(CT)
            gt = gt[gt["mpra_epsilon"].notna()][["variant1", "variant2", "cell_type", "mpra_epsilon", "mpra_epsilon_siraj_released"]]
            t2u = pairs[pairs["is_nonadditive"] & pairs["I_exp_official"].notna()].merge(gt, on=["variant1", "variant2", "cell_type"], how="left")
            assert len(t2u) == 143 and t2u["mpra_epsilon"].notna().all()
            # canonical set was regenerated after the Siraj sign fix: I_exp_official is now the ref/alt epsilon
            assert np.allclose(t2u["mpra_epsilon"], t2u["I_exp_official"])
        for model in MODELS:
            pm = pf[pf["model"] == model]
            sm = sf[sf["model"] == model]
            # ---------------- T1 significant
            u1 = svs[svs["is_sig"]].merge(sm, on=["variant_key", "cell_type"], how="left")
            if ds == "siraj":
                check(f"siraj T1 emVar original zero-shot {model}", spearmanr(u1["acc_his"], u1["experimental_effect"], nan_policy="omit")[0],
                      T1.loc["T1 rho, emVar subset", f"zero_shot:{model}"])
            else:
                check(f"abell T1 sig original zero-shot {model}", spearmanr(u1["acc_his"], u1["experimental_effect"], nan_policy="omit")[0],
                      TA2[(TA2.Dataset == "Abell") & (TA2.Model == LAB[model]) & (TA2.Readout == "zero-shot")]["T1 rho sig"].iloc[0])
            r, d = evaluate("T1 significant", ds, model, u1, "experimental_effect", "locus_group", PRIMARY, ["spearman", "pearson"], rng, args.n_boot, "cell_type")
            rows += r
            diffs += d
            # ---------------- T2
            if ds == "siraj":
                u2 = t2u.merge(pm, on=["pair_id", "cell_type"], how="left")
                check(f"siraj T2 original (corrected target, post-K562-fix Table 1) {model}", spearmanr(u2["acc_his"], u2["mpra_epsilon"])[0],
                      T1.loc["T2 interaction rho", f"zero_shot:{model}"])
                r, d = evaluate("T2 (corrected eps, 143 pairs)", ds, model, u2, "mpra_epsilon", "locus_group", PRIMARY, ["spearman", "pearson"],
                                rng, args.n_boot, "cell_type")
                rows += r
                diffs += d
                # matched constituent variants of the T2 pairs
                mv = pd.concat([t2u[["variant1", "cell_type"]].rename(columns={"variant1": "variant_key"}),
                                t2u[["variant2", "cell_type"]].rename(columns={"variant2": "variant_key"})]).drop_duplicates()
                um = mv.merge(svs, on=["variant_key", "cell_type"], how="inner").merge(sm, on=["variant_key", "cell_type"], how="left")
                r, d = evaluate("T1 matched (T2 constituent variants)", ds, model, um, "experimental_effect", "locus_group", PRIMARY,
                                ["spearman", "pearson"], rng, args.n_boot, "cell_type")
                rows += r
                diffs += d
                # per cell type (T1 significant and T2): point + 1,000-resample CI
                for ct in sorted(u1["cell_type"].unique()):
                    for task, uu, yc in [("T1 significant", u1, "experimental_effect"), ("T2 (corrected eps, 143 pairs)", u2, "mpra_epsilon")]:
                        sub = uu[uu["cell_type"] == ct]
                        if len(sub) < 10:
                            continue
                        for f in PRIMARY + SECONDARY:
                            ss = sub.dropna(subset=[f])
                            if len(ss) < 10:
                                percell.append({"task": task, "model": model, "cell_type": ct, "family": f, "spearman": np.nan, "n": len(ss),
                                                "note": "unavailable"})
                                continue
                            cs = pd.factorize(ss["locus_group"])[0]
                            Cs = cs.max() + 1
                            bb = [spearmanr(ss[f].to_numpy()[ii], ss[yc].to_numpy()[ii])[0]
                                  for ii in (np.repeat(np.arange(len(ss)), np.bincount(rng.integers(0, Cs, Cs), minlength=Cs)[cs]) for _ in range(1000))]
                            percell.append({"task": task, "model": model, "cell_type": ct, "family": f, "spearman": spearmanr(ss[f], ss[yc])[0],
                                            "ci_lo": np.nanpercentile(bb, 2.5), "ci_hi": np.nanpercentile(bb, 97.5), "n": len(ss)})
            else:
                u2 = pairs.merge(pm, on=["pair_id", "cell_type"], how="left")
                check(f"abell T2 all pairs original {model}", spearmanr(u2["acc_his"], u2["I_exp_fallback"])[0],
                      TA2[(TA2.Dataset == "Abell") & (TA2.Model == LAB[model]) & (TA2.Readout == "zero-shot")]["T2 rho"].iloc[0])
                for task, uu in [("T2 (all 1,673 pairs)", u2), ("T2 (19 non-additive pairs)", u2[u2["is_nonadditive"]])]:
                    r, d = evaluate(task, ds, model, uu, "I_exp_fallback", "locus_group", PRIMARY, ["spearman", "pearson"], rng, args.n_boot, "cell_type")
                    rows += r
                    diffs += d
            # ---------------- T3: canonical pool, max |score| over the pair's canonical rows
            z = pairs.merge(pm, on=["pair_id", "cell_type"], how="left")
            fams3 = PRIMARY + SECONDARY + ["orig_t3"]
            for f in fams3:
                z[f"abs_{f}"] = z[f].abs()
            agg = {"is_nonadditive": "max", "locus_group": "first"}
            agg.update({f"abs_{f}": (lambda s: s.max(skipna=True)) for f in fams3})
            u3 = z.groupby("pkey").agg(agg).reset_index()
            u3 = u3.rename(columns={f"abs_{f}": f for f in fams3})
            u3["label"] = u3["is_nonadditive"].astype(float)
            ref = T1.loc["T3 AUROC", f"zero_shot:{model}"] if ds == "siraj" else \
                TA2[(TA2.Dataset == "Abell") & (TA2.Model == LAB[model]) & (TA2.Readout == "zero-shot")]["T3 AUROC"].iloc[0]
            check(f"{ds} T3 original AUROC {model}", roc_auc_score(u3["label"], u3["orig_t3"]), ref)
            r, d = evaluate("T3 (candidate pool)", ds, model, u3, "label", "locus_group", PRIMARY + ["orig_t3"], ["auroc", "ap"], rng, args.n_boot)
            rows += r
            diffs += d
    pd.DataFrame(rows).to_csv(res / "B2_track_family_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(diffs).to_csv(res / "B2_paired_differences.tsv", sep="\t", index=False)
    pd.DataFrame(percell).to_csv(res / "B2_per_cell_type.tsv", sep="\t", index=False)
    pd.DataFrame(checks).to_csv(res / "B2_reproduction_checks.tsv", sep="\t", index=False)
    print(f"reproduction: {sum(c['match'] for c in checks)}/{len(checks)}")


if __name__ == "__main__":
    main()
