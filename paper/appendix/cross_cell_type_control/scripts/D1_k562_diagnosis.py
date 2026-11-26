#!/usr/bin/env python3
"""Diagnose the low matched-cell T2 rho for K562 (AlphaGenome 0.07 on the 30 complete pairs vs 0.31-0.40 with
other cell types' tracks; Enformer/Borzoi show the same pattern).

Checks:
 1. subset: matched rho on all 45 K562 T2 pairs vs the 30 complete vs the 15 dropped; which cell type is missing
 2. effective sample size: locus groups per cell type; leave-one-pair-out and leave-one-locus-out influence
 3. per modality (acc, his, cage, rna) and per track: Spearman of each K562 track's predicted epsilon with measured
    K562 epsilon; same for HCT116 / HepG2 tracks on the same pairs
 4. properties of the K562 T2 pairs vs other cell types: |eps|, recode sign, interaction type, distance, predicted
    epsilon spread, ties / near-zero predictions
 5. pair-level table for K562 with every cell's prediction
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R = (_PT / "cross_cell_type_control")
ROOT = R.parent
spec = importlib.util.spec_from_file_location("c1", _Path(__file__).resolve().parent / "C1_cross_cell_type.py")
c1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c1)
CELLS = c1.CELLS
OUT = R / "results/diagnosis_k562"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)


def rho(a, b):
    x = pd.DataFrame({"a": a, "b": b}).dropna()
    return (spearmanr(x["a"], x["b"])[0], len(x)) if len(x) >= 5 else (np.nan, len(x))


def main():
    lg, pf, sf, pairs, svs, gt, T1 = c1.load()
    gtk = gt.drop_duplicates(["pkey", "cell_type"]).set_index(["pkey", "cell_type"])
    print("=== 1/2. subset, missing cells, locus groups, influence (score = acc_his)")
    for model in c1.MODELS:
        t2 = c1.build_t2(model, pf, pairs, gt, lg, "acc_his")
        t2["complete"] = t2[[f"pred_{c}" for c in CELLS]].notna().all(axis=1)
        for c in CELLS:
            u = t2[t2["meas_cell"] == c]
            line = [f"{c1.LAB[model]:11s} {c:8s} n={len(u):2d} loci={u['group'].nunique():2d}"]
            for name, uu in [("all", u), ("complete", u[u["complete"]]), ("dropped", u[~u["complete"]])]:
                r, n = rho(uu["matched_pred"], uu["y"])
                line.append(f"{name} {r:+.2f} (n={n})")
            miss = {cc: int(u[f"pred_{cc}"].isna().sum()) for cc in CELLS if cc != c}
            line.append(f"missing preds by cell: {miss}")
            print("  ".join(line))
        if model == "alphagenome":
            k = t2[t2["meas_cell"] == "K562"].reset_index(drop=True)  # all 45 (no completeness filter)
            base = spearmanr(k["pred_K562"], k["y"])[0]
            loo = [spearmanr(k["pred_K562"].drop(i), k["y"].drop(i))[0] - base for i in range(len(k))]
            k["loo_delta_matched"] = loo
            lgo = []
            for g in k["group"].unique():
                kk = k[k["group"] != g]
                lgo.append({"group": g, "n_pairs": int((k["group"] == g).sum()),
                            "rho_K562_without": spearmanr(kk["pred_K562"], kk["y"])[0],
                            "rho_HCT116_without": rho(kk["pred_HCT116"], kk["y"])[0],
                            "rho_HepG2_without": rho(kk["pred_HepG2"], kk["y"])[0]})
            lgo = pd.DataFrame(lgo).sort_values("rho_K562_without", ascending=False)
            print("\nAlphaGenome K562 pairs (all 45): matched rho", round(base, 3), "; locus groups:", k["group"].nunique())
            print("pairs per locus group:", k["group"].value_counts().tolist())
            print("leave-one-locus-out (top 6 by matched rho):\n", lgo.head(6).round(3).to_string(index=False))
            print("largest single-pair influence on matched rho:", np.round(sorted(loo)[:3], 3), np.round(sorted(loo)[-3:], 3))
            lgo.to_csv(OUT / "alphagenome_k562_leave_one_locus_out.tsv", sep="\t", index=False)
            # pair table
            k2 = t2[t2["meas_cell"] == "K562"].copy()
            k2["recode_sign"] = [gtk["siraj_recode_sign"].get((p, "K562"), np.nan) for p in k2["pkey"]]
            k2["interaction_type"] = [gtk["siraj_interaction_type"].get((p, "K562"), np.nan) for p in k2["pkey"]]
            k2["rank_y"] = k2["y"].rank()
            for c in CELLS:
                k2[f"rank_pred_{c}"] = k2[f"pred_{c}"].rank()
            cols = ["pkey", "group", "distance", "y", "recode_sign", "interaction_type", "complete"] + \
                   [f"pred_{c}" for c in CELLS] + [f"meas_{c}" for c in CELLS]
            k2 = k2.merge(pd.DataFrame({"pkey": k["pkey"], "loo_delta_matched": k["loo_delta_matched"]}), on="pkey", how="left")
            k2[cols + ["loo_delta_matched"]].sort_values("y").to_csv(OUT / "alphagenome_k562_t2_pairs.tsv", sep="\t", index=False)

    print("\n=== 3. per modality, AlphaGenome, K562-measured T2 pairs (complete 30 / all 45)")
    t2a = {s: c1.build_t2("alphagenome", c1.add_scores(pf.assign()), pairs, gt, lg, s) for s in ["acc", "his", "cage", "rna", "acc_his"]}
    for s, t in t2a.items():
        t["complete"] = t2a["acc_his"][[f"pred_{c}" for c in CELLS]].notna().all(axis=1).to_numpy()
        u = t[t["meas_cell"] == "K562"]
        vals = []
        for c in CELLS:
            r1, n1 = rho(u[u["complete"]][f"pred_{c}"], u[u["complete"]]["y"])
            r2, n2 = rho(u[f"pred_{c}"], u["y"])
            vals.append(f"{c} {r1:+.2f}/{r2:+.2f} (n {n1}/{n2})")
        print(f"  {s:8s} " + " | ".join(vals))

    print("\n=== 3b. per track: AlphaGenome tracks (K562, HCT116, HepG2) vs measured K562 epsilon")
    t2 = c1.build_t2("alphagenome", pf, pairs, gt, lg, "acc_his")
    kp = t2[t2["meas_cell"] == "K562"][["pkey", "y"]]
    kp["complete"] = t2[t2["meas_cell"] == "K562"][[f"pred_{c}" for c in CELLS]].notna().all(axis=1).to_numpy()
    pid = pairs.drop_duplicates(["pkey", "cell_type"]).set_index(["pkey", "cell_type"])["pair_id"]
    want = {}
    for c in ["K562", "HCT116", "HepG2"]:
        for p in kp["pkey"]:
            if (p, c) in pid.index:
                want[(pid[(p, c)], c)] = p
    ids = {i for i, _ in want}
    path = ROOT / "pair_haplotype/zero_shot/siraj/alphagenome/raw_all_scored_tracks_pair_long.tsv.gz"
    parts = []
    for ch in pd.read_csv(path, sep="\t", usecols=["pair_id", "cell_type", "predicted_epsilon", "output_type", "target_description"],
                          chunksize=2_000_000, low_memory=False):
        parts.append(ch[ch["pair_id"].isin(ids)])
    lt = pd.concat(parts)
    lt["cell_type"] = lt["cell_type"].replace(c1.CT)
    lt["pkey"] = [want.get((i, c)) for i, c in zip(lt["pair_id"], lt["cell_type"])]
    lt = lt[lt["pkey"].notna()].merge(kp, on="pkey")
    lt["fam"] = (lt["output_type"].fillna("") + " | " + lt["target_description"].fillna("")).map(c1_modality)
    rows = []
    for (c, ot, td), g in lt.groupby(["cell_type", "output_type", "target_description"]):
        for name, gg in [("complete", g[g["complete"]]), ("all", g)]:
            r, n = rho(gg["predicted_epsilon"], gg["y"])
            rows.append({"track_cell": c, "output_type": ot, "family": gg["fam"].iloc[0] if len(gg) else None,
                         "track": str(td)[:90], "set": name, "rho": r, "n": n,
                         "sd_pred": gg["predicted_epsilon"].std(), "frac_abs_pred_lt_1e-3": float((gg["predicted_epsilon"].abs() < 1e-3).mean())})
    tr = pd.DataFrame(rows)
    tr.to_csv(OUT / "alphagenome_per_track_vs_k562_eps.tsv", sep="\t", index=False)
    sel = tr[(tr["set"] == "all") & tr["family"].isin(["acc", "his"])].sort_values(["track_cell", "family", "rho"])
    print(sel[["track_cell", "family", "output_type", "track", "rho", "n", "sd_pred"]].round(3).to_string(index=False))
    print("\nmedian per-track rho by track cell x family (all available pairs):")
    print(tr[tr["set"] == "all"].groupby(["track_cell", "family"])["rho"].agg(["median", "min", "max", "size"]).round(2))

    print("\n=== 4. properties of T2 pairs by measured cell type (AlphaGenome predictions)")
    prop = []
    for c in CELLS:
        u = t2[t2["meas_cell"] == c]
        g = gtk.loc[[(p, c) for p in u["pkey"]]]
        prop.append({"cell": c, "n": len(u), "median_abs_eps": u["y"].abs().median(), "frac_eps_pos": (u["y"] > 0).mean(),
                     "frac_recode_minus": (g["siraj_recode_sign"] < 0).mean(), "median_distance": u["distance"].median(),
                     "n_loci": u["group"].nunique(),
                     "sd_matched_pred": u["matched_pred"].std(), "median_abs_matched_pred": u["matched_pred"].abs().median(),
                     "interaction_types": g["siraj_interaction_type"].value_counts().to_dict()})
    print(pd.DataFrame(prop).round(4).to_string(index=False))


def c1_modality(txt: str):
    return c1_modality.sv.modality(txt) and {"DNase": "acc", "H3K": "his", "CAGE": "cage", "RNA": "rna"}.get(c1_modality.sv.modality(txt))


_spec = importlib.util.spec_from_file_location("sv", (_PAPER / "zero_shot/s2f_enformer_borzoi_alphagenome/scripts/summarize_siraj_full_variant_predictions.py"))
c1_modality.sv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c1_modality.sv)

if __name__ == "__main__":
    main()
