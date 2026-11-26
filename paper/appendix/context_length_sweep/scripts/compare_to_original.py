#!/usr/bin/env python3
"""Track-level comparison of a sweep prediction file vs the original 16 kb share predictions: compare_to_original.py NEW.tsv.gz ORIGINAL_raw_long.tsv.gz"""
import sys, pandas as pd, numpy as np
new = pd.read_csv(sys.argv[1], sep="\t")
ids = set(new.pair_id)
it = pd.read_csv(sys.argv[2], sep="\t", chunksize=1_000_000, usecols=["pair_id","cell_type","global_track_index","S00","S10","S01","S11","predicted_epsilon","interval_start","interval_end"])
old = pd.concat([c[c.pair_id.isin(ids)] for c in it])
k=["pair_id","cell_type","global_track_index"]
m = new.merge(old, on=k, suffixes=("_new","_old"))
print("rows new", len(new), "old", len(old), "matched", len(m))
for c in ["S00","S11","predicted_epsilon","interval_start"]:
    d=(m[c+"_new"]-m[c+"_old"]).abs(); print(c, "max_abs_diff", d.max(), "rel", (d/m[c+"_old"].abs().clip(lower=1e-6)).max() if c!="interval_start" else "")
print("eps spearman", m.predicted_epsilon_new.corr(m.predicted_epsilon_old, method="spearman"))
