#!/usr/bin/env python3
"""Check that the all-track sidecar equals the benchmark TSV on the benchmark's own tracks.

check_all_tracks_sidecar.py PREDICTIONS.tsv.gz ALL_TRACKS.npz ALL_TRACKS_MANIFEST.tsv
"""

import sys

import numpy as np
import pandas as pd

tsv, npz_path, manifest_path = sys.argv[1:4]
pred = pd.read_csv(tsv, sep="\t")
z = np.load(npz_path)
man = pd.read_csv(manifest_path, sep="\t")
col = {(o, int(i)): int(c) for o, i, c in zip(man["output_type"], man["local_index"], man["column"])}
row = {(p, ct): r for r, (p, ct) in enumerate(zip(z["pair_id"], z["cell_type"]))}

r_idx = np.array([row[(p, ct)] for p, ct in zip(pred["pair_id"], pred["cell_type"].astype(str))])
c_idx = np.array([col[(o, int(i))] for o, i in zip(pred["output_type"], pred["track_index"])])
max_diff = 0.0
for h, name in enumerate(["S00", "S10", "S01", "S11"]):
    max_diff = max(max_diff, float(np.abs(z["scores"][r_idx, h, c_idx] - pred[name].to_numpy()).max()))
print(f"rows_tsv={len(pred)} sidecar_shape={z['scores'].shape} manifest_tracks={len(man)} max_abs_diff={max_diff:.3g}")
if max_diff > 1e-5:
    raise SystemExit("MISMATCH between sidecar and benchmark TSV")
print("OK: sidecar reproduces every benchmark track value")
