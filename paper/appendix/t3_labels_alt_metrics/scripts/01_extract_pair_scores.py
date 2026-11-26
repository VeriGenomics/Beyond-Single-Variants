#!/usr/bin/env python3
"""Per-pair T3 scores exactly as the paper computes them (23_combined_epistasis_pr.py::load_all_curves),
written out instead of being reduced to curves.

Outputs (results/):
  t3_pair_scores_{dataset}.tsv   one row per canonical pair: pkey, variant1, variant2, distance, label,
                                 zs_<model>, lp_<model>, zs_distance (1/d), lp_distance (OOF logistic on 1/d),
                                 locus_group (frozen probe-fold locus group, for cluster bootstraps)
  t3_pair_cell_zs_siraj.tsv      Siraj zero-shot |I_model| per (pair, cell type) row of the canonical set
  t3_reproduce_check.tsv         AUROC/AP recomputed here vs. the paper's tables (must match to 1e-12)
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
from sklearn.metrics import average_precision_score, roc_auc_score

FIG = Path(str(_PROJECT_ROOT / "paper_outputs"))
sys.path.insert(0, str((_PAPER / "analysis" / "scripts")))
from baseline_lib import distance_feature, load_variant_folds, oof_logistic, pair_fold  # noqa: E402
from common import MODEL_ORDER  # noqa: E402
from common_sets import lp_pair_scores, pair_keys, pair_row_keys  # noqa: E402

spec = importlib.util.spec_from_file_location("m23", (_PAPER / "analysis" / "scripts") / "23_combined_epistasis_pr.py")
m23 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m23)

OUT = (_PT / "t3_labels_alt_metrics") / "results"
FOLDS_FILE = Path(str(_PAPER / "linear_probing/splits"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []
    for dataset in ["siraj", "abell"]:
        folds = load_variant_folds(dataset)
        fold_tab = pd.read_csv(FOLDS_FILE / f"{dataset}_probe_folds.tsv", sep="\t")
        locus = dict(zip(fold_tab["variant_id"], fold_tab["locus_group"]))

        # ---- zero-shot, identical to load_all_curves ----
        zs = m23.load_zeroshot_all_models(dataset)
        zs = zs.dropna(subset=[f"I_{m}" for m in MODEL_ORDER]).copy()
        zs["pkey"] = [m23.pkey(a, b) for a, b in zip(zs["variant1"], zs["variant2"])]
        shared = pair_keys(dataset)
        if dataset == "siraj":
            rk = pair_row_keys(dataset)
            zs = zs[[(k, ct) in rk for k, ct in zip(zs["pkey"], zs["cell_type"])]]
        else:
            zs = zs[zs["pkey"].isin(shared)]
        assert set(zs["pkey"]) == shared
        if dataset == "siraj":
            cell = zs[["pkey", "variant1", "variant2", "cell_type", "label_epistatic"] + [f"I_{m}" for m in MODEL_ORDER]].copy()
            cell["pkey"] = cell["pkey"].map(lambda k: "|".join(k))
            cell.to_csv(OUT / "t3_pair_cell_zs_siraj.tsv", sep="\t", index=False)
        agg = {"variant1": "first", "variant2": "first", "distance": "first", "label_epistatic": "max"}
        for m in MODEL_ORDER:
            zs[f"zs_{m}"] = zs[f"I_{m}"].abs()
            agg[f"zs_{m}"] = "max"
        pair = zs.groupby("pkey", as_index=False).agg(agg)
        pair["label"] = pair["label_epistatic"].astype(bool)

        # ---- linear probe, identical to load_all_curves ----
        for m in MODEL_ORDER:
            lp = lp_pair_scores(dataset, m)
            lp["a"] = lp["epsilon_pred"].abs()
            lp = lp.groupby("pkey", as_index=False)["a"].max().rename(columns={"a": f"lp_{m}"})
            pair = pair.merge(lp, on="pkey", how="left", validate="one_to_one")
        assert pair[[f"lp_{m}" for m in MODEL_ORDER]].notna().all().all()

        # ---- distance baselines (same order-independent definitions) ----
        pair = pair.sort_values("pkey").reset_index(drop=True)
        pos_first = pd.concat([pair[pair["label"]], pair[~pair["label"]]])  # paper evaluates pos then neg; AUROC/AP order-free
        feat = distance_feature(pair["distance"].to_numpy(float))
        pair["zs_distance"] = feat
        # OOF logistic: the paper fits on the pos-first ordering; logistic fit is order-invariant
        pair["lp_distance"] = oof_logistic(feat, pair["label"].to_numpy(int), pair_fold(pair["variant1"], pair["variant2"], folds))
        pair["locus_group"] = pair["variant1"].map(locus)
        assert pair["locus_group"].notna().all()
        del pos_first
        pair["pkey"] = pair["pkey"].map(lambda k: "|".join(k))
        cols = ["pkey", "variant1", "variant2", "distance", "label", "locus_group"] + \
               [f"{r}_{m}" for r in ("zs", "lp") for m in MODEL_ORDER + ["distance"]]
        pair[cols].to_csv(OUT / f"t3_pair_scores_{dataset}.tsv", sep="\t", index=False)

        # ---- reproduce the paper's numbers ----
        y = pair["label"].to_numpy(bool)
        ref = pd.read_csv(FIG / "tables" / "epistasis_classification_pr_roc_by_readout.tsv", sep="\t")
        for r, rname in [("zs", "zero_shot"), ("lp", "linear_probe")]:
            for m in MODEL_ORDER + ["distance"]:
                s = pair[f"{r}_{m}"].to_numpy()
                row = ref[(ref.dataset == dataset) & (ref.readout == rname) & (ref.model == m)]
                checks.append(dict(dataset=dataset, readout=rname, model=m, n=len(y), n_pos=int(y.sum()),
                                   auroc=roc_auc_score(y, s), ap=average_precision_score(y, s),
                                   paper_auroc=float(row["auroc"].iloc[0]) if len(row) else np.nan,
                                   paper_ap=float(row["ap"].iloc[0]) if len(row) else np.nan))
        print(f"{dataset}: {len(pair)} pairs, {int(y.sum())} positives")
    ch = pd.DataFrame(checks)
    ch["abs_diff_auroc"] = (ch["auroc"] - ch["paper_auroc"]).abs()
    ch["abs_diff_ap"] = (ch["ap"] - ch["paper_ap"]).abs()
    ch.to_csv(OUT / "t3_reproduce_check.tsv", sep="\t", index=False)
    print(ch.round(4).to_string(index=False))
    bad = ch[(ch["abs_diff_auroc"] > 1e-9) | (ch["abs_diff_ap"] > 1e-9)]
    if len(bad):
        print("WARNING: mismatches vs paper table:\n", bad.to_string(index=False))


if __name__ == "__main__":
    main()
