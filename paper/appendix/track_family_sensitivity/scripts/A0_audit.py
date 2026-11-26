#!/usr/bin/env python3
"""Step 1 audit: which per-track, per-haplotype predictions are cached for each model x cell type."""
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/

import importlib.util, sys
from pathlib import Path
import pandas as pd
R = (_PT / "track_family_sensitivity")
ROOT = R.parent
W = _PROJECT_ROOT
spec = importlib.util.spec_from_file_location("sv", (_PAPER / "zero_shot/s2f_enformer_borzoi_alphagenome/scripts/summarize_siraj_full_variant_predictions.py")); sv = importlib.util.module_from_spec(spec); spec.loader.exec_module(sv)
spec = importlib.util.spec_from_file_location("p26", _PAPER / "analysis/scripts/26_primary_modality_balanced_correlations.py"); p26 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p26)
rows = []
for ds in ["siraj", "abell"]:
    for model in ["enformer", "borzoi", "alphagenome"]:
        path = ROOT / f"pair_haplotype/zero_shot/{ds}/{model}/raw_all_scored_tracks_pair_long.tsv.gz"
        hdr = pd.read_csv(path, sep="\t", nrows=0).columns.tolist()
        cols = [c for c in ["cell_type", "output_type", "target_description", "target_index", "global_track_index", "S00", "S10", "S01", "S11"] if c in hdr]
        seen = []
        for ch in pd.read_csv(path, sep="\t", usecols=cols, chunksize=2_000_000, low_memory=False):
            tid = "global_track_index" if "global_track_index" in ch else "target_index"
            if "output_type" not in ch: ch["output_type"] = ""
            seen.append(ch.drop_duplicates(["cell_type", tid])[["cell_type", "output_type", "target_description", tid]].rename(columns={tid: "tid"}))
        t = pd.concat(seen).drop_duplicates(["cell_type", "tid"])
        if model == "alphagenome":
            txt = t[["output_type", "target_description"]].fillna("").astype(str).agg(" | ".join, axis=1)
        else:
            txt = t["target_description"].fillna("").astype(str)
        t["family_T1classifier"] = txt.map(sv.modality)
        t["family_paper_T2classifier"] = p26.classify_modality(t)
        t["dataset"], t["model"] = ds, model
        rows.append(t)
        print(ds, model, "haplotype columns present:", [c for c in ["S00", "S10", "S01", "S11"] if c in hdr], flush=True)
A = pd.concat(rows)
A.to_csv(R / "results/A0_pair_track_inventory.tsv.gz", sep="\t", index=False, compression="gzip")
print(A.groupby(["dataset", "model", "cell_type", "family_T1classifier"]).size().unstack(fill_value=0).to_string())
print(pd.crosstab([A.model, A.family_T1classifier], A.family_paper_T2classifier).to_string())
print(A.groupby(["model", "output_type"]).size().to_string())
# T1 track-set track counts
for ds, f in [("siraj", W / "share/siraj_full_single_variant_minimal_share/data/siraj_full_single_variant_variant_scores_by_track_set.tsv.gz"),
              ("abell", W / "share/abell_full_single_variant_minimal_share/data/abell_full_single_variant_variant_scores_by_track_set.tsv.gz")]:
    parts = []
    for ch in pd.read_csv(f, sep="\t", usecols=lambda c: c in {"cell_type", "model", "track_set", "n_tracks"}, chunksize=3_000_000):
        if "cell_type" not in ch: ch["cell_type"] = "GM12878"
        parts.append(ch.groupby(["model", "cell_type", "track_set"])["n_tracks"].agg(["median", "size"]))
    T = pd.concat(parts).groupby(level=[0, 1, 2]).agg({"median": "median", "size": "sum"})
    T.to_csv(R / f"results/A0_T1_trackset_counts_{ds}.tsv", sep="\t")
    print(ds, "T1 track sets (median n_tracks, n rows):"); print(T.unstack("track_set")["median"].to_string())
