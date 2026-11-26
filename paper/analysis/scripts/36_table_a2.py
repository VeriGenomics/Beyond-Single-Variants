#!/usr/bin/env python
"""Table A2: full results, all datasets x models x readouts, on the common
sets (every unit scored by all 5 models under both readouts), with the same
scores and single gLM probe layer as Table 1:

- Zero-shot S2F: modality-balanced DNase/H3K score; NT/Evo2: sequence-only.
- Probe: per-variant out-of-fold predictions; NT/Evo2 layer = glm_probe_layer.
- Siraj/Abell T1 over the single-variant sets (all / significant); T2 against
  official epsilon (Siraj 143 official pairs; Abell all 1,673 pairs); T3 over
  the full pair pool (= Figure 4 / Table 1). 1/Distance: zero-shot = model-free
  1/distance ranking; probe = 1-feature OOF regression on 1/distance (canonical folds).
- Kircher (T1 only): common set built here from the Figure 10 subset (19,933
  measurements); mean per-element |rho| over elements, all variants and
  FDR<0.05 (BH within element). Written to tables/common_sets/kircher_single_variant.tsv.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from common import MODEL_ORDER, PROBE_RESULTS, PROJECT, SHARE, TABLES, normalize_cell_type_column
from common_sets import TRACK_MODELS, glm_probe_layer, load_official_pairs, load_pair_rows, load_sv_set


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


primary = load_script("primary_mb", "26_primary_modality_balanced_correlations.py")
fixed = load_script("fixed_tracksets", "17_fixed_tracksets_significant_only.py")
m22 = load_script("fig3", "22_combined_pairwise_scatter.py")
m23 = load_script("fig4", "23_combined_epistasis_pr.py")
LP_PRED_DIR = PROBE_RESULTS
LABEL = {"enformer": "Enformer", "borzoi": "Borzoi", "alphagenome": "AlphaGenome", "nt": "NT", "evo2": "Evo 2", "distance": "1/Distance"}


def rho(x, y):
    return float(spearmanr(x, y)[0])


def vkey_from_track_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.rsplit("|", n=1).str[-1].str.replace(">", ":", regex=False)


# ------------------------------------------------------------------ Siraj / Abell

def t1_single_variant(dataset):
    sv = load_sv_set(dataset)
    single = primary.read_single_balanced(primary.SINGLE_FILES[dataset], dataset, 500_000)
    single["variant_key"] = vkey_from_track_id(single["variant_id"])
    single = normalize_cell_type_column(single)
    if dataset == "abell":
        single["cell_type"] = "GM12878"
    out = {}
    for model in MODEL_ORDER:
        if model in TRACK_MODELS:
            p = single[single["model"] == model][["variant_key", "cell_type", "primary_score"]].rename(columns={"primary_score": "zs"})
            m = sv.merge(p.drop_duplicates(["variant_key", "cell_type"]), on=["variant_key", "cell_type"], how="left")
        else:
            p = (fixed.load_nt_abell_predictions_patched() if (dataset == "abell" and model == "nt")
                 else fixed.load_sequence_only_predictions_corrected(dataset, model))
            m = sv.merge(p.rename(columns={"prediction": "zs"}).drop_duplicates("variant_key"), on="variant_key", how="left")
        lp = pd.read_csv(SHARE / "single_variant/linear_probing" / dataset / model / "prediction_unique.tsv.gz",
                         sep="\t", usecols=["layer", "variant_id", "cell_type", "y_pred"])
        if model not in TRACK_MODELS:
            lp = lp[lp["layer"] == glm_probe_layer(dataset, model)]
        lp = normalize_cell_type_column(lp).rename(columns={"variant_id": "variant_key", "y_pred": "lp"})
        if dataset == "abell":
            lp["cell_type"] = "GM12878"
        m = m.merge(lp[["variant_key", "cell_type", "lp"]].drop_duplicates(["variant_key", "cell_type"]), on=["variant_key", "cell_type"], how="left")
        if m[["zs", "lp"]].isna().any().any():
            raise ValueError(f"{dataset} T1 {model}: missing scores on the common set")
        sig = m[m["is_sig"]]
        for readout, col in [("zero-shot", "zs"), ("probe", "lp")]:
            out[(model, readout)] = {"T1_all": rho(m["experimental_effect"], m[col]), "T1_sig": rho(sig["experimental_effect"], sig[col])}
        print(f"{dataset} T1 {model}: n={len(m)}, sig n={len(sig)}")
    return out


def t2_t3(dataset, rows, curves):
    row_zs, row_lp = rows
    out = {}
    for model in MODEL_ORDER:
        for readout, d, a, b, key in [("zero-shot", row_zs[model], "I_exp_fallback", "prediction", "zero_shot"),
                                      ("probe", row_lp[model], "epsilon_exp", "epsilon_pred", "linear_probe")]:
            c = curves[(dataset, key)][model]
            out[(model, readout)] = {"T2": rho(d[a], d[b]), "T3_AUROC": c["auroc"], "T3_AP": c["ap"]}
    # 1/distance: zero-shot = model-free ranking; probe = fitted out-of-fold
    # on the canonical folds (T3 values come from the same Figure 4 curves).
    t2pop = load_official_pairs(dataset) if dataset == "siraj" else load_pair_rows(dataset)
    t2y = t2pop["I_exp_official"] if dataset == "siraj" else t2pop["I_exp_fallback"]
    u = load_pair_rows(dataset).groupby("pkey").agg(distance=("distance", "first"), y=("is_nonadditive", "max"))
    out[("distance", "zero-shot")] = {
        "T2": rho(t2y, 1 / t2pop["distance"]), "T3_AUROC": roc_auc_score(u["y"], 1 / u["distance"]),
        "T3_AP": average_precision_score(u["y"], 1 / u["distance"])}
    fitted = m22.distance_oof_prediction(t2pop.assign(_y=t2y.to_numpy()), "_y", m22.load_variant_folds(dataset))
    c = curves[(dataset, "linear_probe")]["distance"]
    out[("distance", "probe")] = {"T2": rho(t2y, fitted), "T3_AUROC": c["auroc"], "T3_AP": c["ap"]}
    return out


# ------------------------------------------------------------------ Kircher

def kircher_rows():
    gt = pd.read_csv(PROJECT / "kircher_figure10_inputs/figure10_observed_all_variants.tsv", sep="\t")
    gt["variant_key"] = vkey_from_track_id(gt["variant_id"])
    gt["fdr"] = np.nan
    for _, g in gt.groupby("element"):
        ok = g["observed_p_value"].notna()
        gt.loc[g.index[ok], "fdr"] = false_discovery_control(g.loc[ok, "observed_p_value"].to_numpy())
    gt = gt.dropna(subset=["observed_log2_effect"])[["element", "variant_key", "observed_log2_effect", "fdr"]]

    kb = primary.read_kircher_balanced()
    kb["variant_key"] = vkey_from_track_id(kb["variant_id"])
    zs = {m: kb[kb["model"] == m].drop_duplicates(["element", "variant_key"]).set_index(["element", "variant_key"])["primary_score"]
          for m in TRACK_MODELS}
    nt = pd.read_csv(PROJECT / "Kircher/kircher_nt_unique_variant_predictions.tsv", sep="\t")
    nt = nt[nt["scoring_status"].astype(str).eq("ok")].drop_duplicates("variant_hg38").set_index("variant_hg38")["nt_score"]
    ev = pd.read_csv(PROJECT / "Kircher/kircher_evo2_unique_variant_predictions.tsv", sep="\t")
    ev = ev[ev["score_status"].astype(str).eq("ok")].drop_duplicates("variant_key").set_index("variant_key")["evo2_delta_score"]

    df = gt.copy()
    idx = pd.MultiIndex.from_frame(df[["element", "variant_key"]])
    for m in TRACK_MODELS:
        df[f"zs_{m}"] = zs[m].reindex(idx).to_numpy()
    df["zs_nt"] = df["variant_key"].map(nt)
    df["zs_evo2"] = df["variant_key"].map(ev)
    for m in MODEL_ORDER:
        files = sorted((LP_PRED_DIR / m / "predictions/single_variant/kircher").glob("probe_predictions_*.tsv.gz"))
        if m not in TRACK_MODELS:
            layer = glm_probe_layer("kircher", m)
            files = [f for f in files if f.name.endswith(f"_kircher_{layer}.tsv.gz")]
        p = pd.read_csv(files[0], sep="\t").drop_duplicates("variant_id").set_index("variant_id")["y_pred"]
        df[f"lp_{m}"] = df["variant_key"].map(p)
    cols = [f"{r}_{m}" for r in ["zs", "lp"] for m in MODEL_ORDER]
    common = df.dropna(subset=cols).copy()
    common["is_sig"] = common["fdr"] < 0.05
    common[["element", "variant_key", "observed_log2_effect", "fdr", "is_sig"]].to_csv(
        TABLES / "common_sets/kircher_single_variant.tsv", sep="\t", index=False)
    print(f"Kircher common set: {len(common)} of {len(gt)} measurements, {common['element'].nunique()} elements, "
          f"{int(common['is_sig'].sum())} FDR<0.05")

    out = {}
    for m in MODEL_ORDER:
        for readout, pre in [("zero-shot", "zs"), ("probe", "lp")]:
            vals = {}
            for name, sub in [("T1_all", common), ("T1_sig", common[common["is_sig"]])]:
                per = [abs(rho(g["observed_log2_effect"], g[f"{pre}_{m}"])) for _, g in sub.groupby("element") if len(g) >= 10]
                vals[name] = float(np.mean(per))
            out[(m, readout)] = vals
    return out


def main():
    curves = m23.load_all_curves()
    abell_zs, abell_lp, _, siraj_zs, siraj_lp = m22.build_rows()
    results = {
        "Siraj": {**{k: v for k, v in t1_single_variant("siraj").items()}},
        "Abell": {**{k: v for k, v in t1_single_variant("abell").items()}},
    }
    for ds, key, rows in [("Siraj", "siraj", (siraj_zs, siraj_lp)), ("Abell", "abell", (abell_zs, abell_lp))]:
        for k, v in t2_t3(key, rows, curves).items():
            results[ds].setdefault(k, {}).update(v)
    results["Kircher"] = kircher_rows()

    out = []
    for ds in ["Siraj", "Abell", "Kircher"]:
        for readout in ["zero-shot", "probe"]:
            for m in MODEL_ORDER + ["distance"]:
                v = results[ds].get((m, readout))
                if v is None:
                    continue
                out.append({"Dataset": ds, "Model": LABEL[m], "Readout": readout,
                            "T1 rho all": v.get("T1_all", np.nan), "T1 rho sig": v.get("T1_sig", np.nan),
                            "T2 rho": v.get("T2", np.nan), "T3 AUROC": v.get("T3_AUROC", np.nan), "T3 AP": v.get("T3_AP", np.nan)})
    t = pd.DataFrame(out)
    t.to_csv(TABLES / "table_a2.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 200):
        print(t.round(3).to_string(index=False))
    print("layers:", {ds: {m: glm_probe_layer(ds, m) for m in ["nt", "evo2"]} for ds in ["siraj", "abell", "kircher"]})


if __name__ == "__main__":
    main()
