#!/usr/bin/env python
"""Table 1 (Siraj main results), computed from the canonical common sets with
the same code paths as the figures:

T1  Spearman(predicted, measured log2Skew) over the Siraj single-variant set
    (all variant x cell-type values, and the emVar subset). Zero-shot: track
    models = modality-balanced DNase/H3K score (as in Figure 1), NT/Evo2 =
    sequence-only score. Linear probe: per-variant out-of-fold predictions.
    The emVar row equals Figure 1 Panel A (zero-shot) / Figure 2 "Siraj pooled".
T2  Interaction Spearman on the set's official non-additive pairs (= Figure 3).
T3  AUROC / AP over the full canonical pair pool at natural prevalence (= Figure 4).
T4  GEUVADIS full-haplotype vs additive on Figure 6's fixed 300-gene set.
1/distance baseline for T2/T3: zero-shot column model-free (pairs ranked by
1/distance); probe column a 1-feature out-of-fold linear (T2) / logistic (T3)
regression on 1/distance, trained on the same canonical folds as the model probes.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from common import MODEL_ORDER, PROJECT, SHARE, TABLES, normalize_cell_type_column
from common_sets import TRACK_MODELS, glm_probe_layer, load_sv_set


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


primary = load_script("primary_mb", "26_primary_modality_balanced_correlations.py")
fixed = load_script("fixed_tracksets", "17_fixed_tracksets_significant_only.py")
m22 = load_script("fig3", "22_combined_pairwise_scatter.py")
m23 = load_script("fig4", "23_combined_epistasis_pr.py")
GEUVADIS = PROJECT / "sasse2023_fig1c_reproduction/pilot_results/final/all5_gene_summary.tsv"
GEUVADIS_GENES = PROJECT / "sasse2023_fig1c_reproduction/pilot_results/final/figure6_common_300_genes.tsv"


def rho(x, y):
    return float(spearmanr(x, y)[0])


def t1_rows():
    sv = load_sv_set("siraj")
    single = primary.read_single_balanced(primary.SINGLE_FILES["siraj"], "siraj", 500_000)
    single["variant_key"] = single["variant_id"].astype(str).str.rsplit("|", n=1).str[-1].str.replace(">", ":", regex=False)
    single = normalize_cell_type_column(single)
    out = {}
    for model in MODEL_ORDER:
        if model in TRACK_MODELS:
            p = single[single["model"] == model][["variant_key", "cell_type", "primary_score"]].rename(columns={"primary_score": "zs"})
            m = sv.merge(p.drop_duplicates(["variant_key", "cell_type"]), on=["variant_key", "cell_type"], how="left")
        else:
            p = fixed.load_sequence_only_predictions_corrected("siraj", model).rename(columns={"prediction": "zs"})
            m = sv.merge(p, on="variant_key", how="left")
        lp = pd.read_csv(SHARE / "single_variant/linear_probing/siraj" / model / "prediction_unique.tsv.gz",
                         sep="\t", usecols=["layer", "variant_id", "cell_type", "y_pred"])
        if model not in TRACK_MODELS:
            lp = lp[lp["layer"] == glm_probe_layer("siraj", model)]
        lp = normalize_cell_type_column(lp).rename(columns={"variant_id": "variant_key", "y_pred": "lp"})
        m = m.merge(lp[["variant_key", "cell_type", "lp"]].drop_duplicates(["variant_key", "cell_type"]),
                    on=["variant_key", "cell_type"], how="left")
        if m[["zs", "lp"]].isna().any().any():
            raise ValueError(f"T1 {model}: missing scores on the canonical set")
        sig = m[m["is_sig"]]
        out[model] = {
            ("T1 rho, all variants", "zero_shot"): rho(m["experimental_effect"], m["zs"]),
            ("T1 rho, all variants", "linear_probe"): rho(m["experimental_effect"], m["lp"]),
            ("T1 rho, emVar subset", "zero_shot"): rho(sig["experimental_effect"], sig["zs"]),
            ("T1 rho, emVar subset", "linear_probe"): rho(sig["experimental_effect"], sig["lp"]),
        }
        print(f"T1 {model}: n={len(m)} values ({m['variant_key'].nunique()} variants), emVar n={len(sig)}")
    return out


def t2_rows():
    _, _, _, row3, row4 = m22.build_rows()
    out = {}
    for model in MODEL_ORDER:
        out[model] = {
            ("T2 interaction rho", "zero_shot"): rho(row3[model]["I_exp_fallback"], row3[model]["prediction"]),
            ("T2 interaction rho", "linear_probe"): rho(row4[model]["epsilon_exp"], row4[model]["epsilon_pred"]),
        }
    src = row3[MODEL_ORDER[0]][["variant1", "variant2", "I_exp_fallback"]]
    folds = m22.load_variant_folds("siraj")
    out["distance"] = {
        ("T2 interaction rho", "zero_shot"): rho(src["I_exp_fallback"], m22.distance_score(src["variant1"], src["variant2"])),
        ("T2 interaction rho", "linear_probe"): rho(src["I_exp_fallback"], m22.distance_oof_prediction(src, "I_exp_fallback", folds)),
    }
    print(f"T2: n={len(row3[MODEL_ORDER[0]])} pairs")
    return out


def t3_rows():
    curves = m23.load_all_curves()
    out = {}
    for readout in ["zero_shot", "linear_probe"]:
        for model, c in curves[("siraj", readout)].items():
            out.setdefault(model, {})[("T3 AUROC", readout)] = c["auroc"]
            out[model][("T3 AP", readout)] = c["ap"]
            n, prev = c["n"], c["baseline"]
    print(f"T3: n={n} pairs, prevalence={prev:.3f}")
    return out


def t4_rows():
    # Fixed, performance-blind 300-gene subset (75 per common-variant-burden
    # quartile) used by Figure 6.
    genes = set(pd.read_csv(GEUVADIS_GENES, sep="\t")["gene_id"])
    df = pd.read_csv(GEUVADIS, sep="\t")
    df = df[df["gene_id"].isin(genes)].drop_duplicates(["model", "gene_id"])
    out = {}
    for model, g in df.groupby("model"):
        out[model] = {
            ("T4 median delta rho_g", "zero_shot"): float(g["delta_rho"].median()),
            ("T4 % genes delta rho_g > 0", "zero_shot"): float((g["delta_rho"] > 0).mean() * 100),
        }
    print(f"T4: {len(genes)} genes (Figure 6 set), {int(df['n_individuals'].iloc[0])} individuals")
    return out


def main():
    cells = {}
    for part in [t1_rows(), t2_rows(), t3_rows(), t4_rows()]:
        for model, vals in part.items():
            cells.setdefault(model, {}).update(vals)
    predictors = MODEL_ORDER + ["distance"]
    metrics = ["T1 rho, all variants", "T1 rho, emVar subset", "T2 interaction rho", "T3 AUROC", "T3 AP",
               "T4 median delta rho_g", "T4 % genes delta rho_g > 0"]
    rows = []
    for metric in metrics:
        row = {"metric": metric}
        for readout in ["zero_shot", "linear_probe"]:
            for p in predictors:
                row[f"{readout}:{p}"] = cells.get(p, {}).get((metric, readout), np.nan)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "table1_siraj.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(3).to_string(index=False))
    print(f"Wrote {TABLES / 'table1_siraj.tsv'}")


if __name__ == "__main__":
    main()
