#!/usr/bin/env python3
"""Per-unit modality-family scores for Enformer / Borzoi / AlphaGenome, from existing predictions only.

Modality of each selected track = the classifier used to build the paper's single-variant track sets
(scripts/summarize_siraj_full_variant_predictions.py::modality; AlphaGenome text = output_type | description),
so T1 and T2/T3 families are defined identically. On these tracks it agrees exactly with the paper's T2
classifier for accessibility and histone (audit A0).

Pairs (T2/T3): per (pair_id, cell_type) mean predicted_epsilon (= S11 - S10 - S01 + S00 per track, published
transform) within DNase(+ATAC) / H3K / CAGE / RNA, with track counts; plus the paper's T3 score
median_predicted_epsilon (all selected tracks) from pair_summary.tsv.
Single variants (T1): per (cell_type, variant) modality means recovered exactly from the published track-set
means: DNase; H3K = (mean_DH*n_DH - mean_D*n_D)/(n_DH - n_D); CAGE; RNA. SNVs only (as the paper).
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

R = (_PT / "track_family_sensitivity")
ROOT = R.parent
W = _PROJECT_ROOT
spec = importlib.util.spec_from_file_location("sv", (_PAPER / "zero_shot/s2f_enformer_borzoi_alphagenome/scripts/summarize_siraj_full_variant_predictions.py"))
sv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sv)
MODELS = ["enformer", "borzoi", "alphagenome"]
FAM = {"DNase": "acc", "H3K": "his", "CAGE": "cage", "RNA": "rna"}
CT = {"HEPG2": "HepG2", "SKNSH": "SK-N-SH"}


def pair_families(ds: str) -> pd.DataFrame:
    out = []
    for model in MODELS:
        path = ROOT / f"pair_haplotype/zero_shot/{ds}/{model}/raw_all_scored_tracks_pair_long.tsv.gz"
        hdr = pd.read_csv(path, sep="\t", nrows=0).columns
        cols = [c for c in ["pair_id", "cell_type", "predicted_epsilon", "output_type", "target_description"] if c in hdr]
        acc = []
        for ch in pd.read_csv(path, sep="\t", usecols=cols, chunksize=2_000_000, low_memory=False):
            txt = (ch[["output_type", "target_description"]].fillna("").astype(str).agg(" | ".join, axis=1) if model == "alphagenome"
                   else ch["target_description"].fillna("").astype(str))
            ch["fam"] = txt.map(sv.modality).map(FAM)
            ch = ch[ch["fam"].notna()]
            g = ch.groupby(["pair_id", "cell_type", "fam"])["predicted_epsilon"].agg(["sum", "size"])
            acc.append(g)
        g = pd.concat(acc).groupby(level=[0, 1, 2]).sum()
        m = (g["sum"] / g["size"]).unstack("fam")
        n = g["size"].unstack("fam").add_prefix("n_")
        f = m.join(n).reset_index()
        ps = pd.read_csv(ROOT / f"pair_haplotype/zero_shot/{ds}/{model}/pair_summary.tsv", sep="\t", usecols=["pair_id", "cell_type", "median_predicted_epsilon"])
        f = f.merge(ps, on=["pair_id", "cell_type"], how="outer")
        f["model"] = model
        out.append(f)
        print(ds, model, len(f), "pair x cell rows; tracks per family (median):",
              {c: float(f[c].median()) for c in f.columns if c.startswith("n_")}, flush=True)
    df = pd.concat(out, ignore_index=True)
    df["cell_type"] = df["cell_type"].replace(CT)
    if ds == "abell":
        df["cell_type"] = "GM12878"
    return df


def single_families(ds: str) -> pd.DataFrame:
    f = W / f"share/{ds}_full_single_variant_minimal_share/data/{ds}_full_single_variant_variant_scores_by_track_set.tsv.gz"
    keep = {"DNase", "DNase+H3K", "CAGE", "RNA"}
    parts = []
    for ch in pd.read_csv(f, sep="\t", chunksize=3_000_000, low_memory=False):
        ch = ch[ch["track_set"].isin(keep) & ch["is_snv"].astype(str).str.lower().isin(["true", "1"])]
        if "cell_type" not in ch:
            ch["cell_type"] = "GM12878"
        parts.append(ch[["cell_type", "variant_id", "model", "track_set", "predicted_effect", "n_tracks"]])
    d = pd.concat(parts, ignore_index=True)
    d["model"] = d["model"].replace({"alphagenome_pt": "alphagenome"})
    v = d.pivot_table(index=["cell_type", "variant_id", "model"], columns="track_set", values="predicted_effect", aggfunc="first")
    n = d.pivot_table(index=["cell_type", "variant_id", "model"], columns="track_set", values="n_tracks", aggfunc="first")
    o = pd.DataFrame(index=v.index)
    o["acc"], o["n_acc"] = v["DNase"], n["DNase"]
    nh = n["DNase+H3K"] - n["DNase"]
    o["his"] = np.where(nh > 0, (v["DNase+H3K"] * n["DNase+H3K"] - v["DNase"] * n["DNase"]) / nh.replace(0, np.nan), np.nan)
    o["n_his"] = nh
    o["cage"], o["n_cage"] = v.get("CAGE"), n.get("CAGE")
    o["rna"], o["n_rna"] = v.get("RNA"), n.get("RNA")
    o = o.reset_index()
    o["cell_type"] = o["cell_type"].replace(CT)
    # variant key as in the paper (26/36): strip '<dataset>|<cell>|' prefix and '>' -> ':'
    o["variant_key"] = o["variant_id"].astype(str).str.rsplit("|", n=1).str[-1].str.replace(">", ":", regex=False)
    print(ds, "single-variant family rows:", len(o), flush=True)
    return o


def main():
    (R / "results").mkdir(exist_ok=True)
    for ds in ["siraj", "abell"]:
        pair_families(ds).to_csv(R / f"results/B1_pair_families_{ds}.tsv.gz", sep="\t", index=False, compression="gzip")
        single_families(ds).to_csv(R / f"results/B1_single_families_{ds}.tsv.gz", sep="\t", index=False, compression="gzip")
    print("B1 done")


if __name__ == "__main__":
    main()
