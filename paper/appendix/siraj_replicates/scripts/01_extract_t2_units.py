#!/usr/bin/env python3
"""Dump the exact Siraj T2 evaluation units (143 pairs) with every model's prediction.

Nothing is re-implemented: the paper's own Figure-3 / Table-1 module
(paper/analysis/scripts/22_combined_pairwise_scatter.py::build_rows) is
imported unchanged. For each of the 5 models it returns, per pair, the measured
epsilon used by T2 (`I_exp_official` = Siraj `mpra_epsilon`) and the prediction:
  zero-shot  : modality-balanced track epsilon (Enformer/Borzoi/AlphaGenome) or
               sequence-likelihood epsilon (NT/Evo2)
  linear probe: pair-transfer probe epsilon_pred (best layer for NT/Evo2)
The script asserts that Spearman(measured, prediction) reproduces
paper_outputs/tables/table1_siraj.tsv ("T2 interaction rho") for all
10 model x readout cells before writing anything.

Output: results/t2_units_predictions.tsv (one row per pair x model x readout).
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
from scipy.stats import spearmanr

NC = (_PT / "siraj_replicates")
FIG = Path(str(_PROJECT_ROOT / "paper_outputs"))
sys.path.insert(0, str((_PAPER / "analysis" / "scripts")))

from common import MODEL_ORDER  # noqa: E402

spec = importlib.util.spec_from_file_location("m22", (_PAPER / "analysis" / "scripts") / "22_combined_pairwise_scatter.py")
m22 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m22)


def main() -> None:
    row1, row2, abell_sig, row3, row4 = m22.build_rows()
    table1 = pd.read_csv(FIG / "tables" / "table1_siraj.tsv", sep="\t").set_index("metric")
    frames = []
    for model in MODEL_ORDER:
        zs = row3[model].rename(columns={"I_exp_fallback": "measured_epsilon_T2", "prediction": "prediction"})
        lp = row4[model].rename(columns={"epsilon_exp": "measured_epsilon_T2", "epsilon_pred": "prediction"})
        for readout, d in [("zero_shot", zs), ("linear_probe", lp)]:
            rho = float(spearmanr(d["measured_epsilon_T2"], d["prediction"])[0])
            ref = float(table1.loc["T2 interaction rho", f"{readout}:{model}"])
            if abs(rho - ref) > 1e-9:
                raise SystemExit(f"T2 reproduction failed for {readout}:{model}: {rho} vs Table 1 {ref}")
            print(f"reproduced {readout:12s} {model:12s} rho={rho:.4f} (Table 1 {ref:.4f}) n={len(d)}")
            frames.append(d[["variant1", "variant2", "measured_epsilon_T2", "prediction"]].assign(model=model, readout=readout))
    # 1/distance reference baseline exactly as in the paper (zero-shot column)
    src = row3[MODEL_ORDER[0]]
    dist = m22.distance_score(src["variant1"], src["variant2"])
    rho = float(spearmanr(src["I_exp_fallback"], dist)[0])
    ref = float(table1.loc["T2 interaction rho", "zero_shot:distance"])
    assert abs(rho - ref) < 1e-9, (rho, ref)
    frames.append(pd.DataFrame({"variant1": src["variant1"], "variant2": src["variant2"],
                                "measured_epsilon_T2": src["I_exp_fallback"], "prediction": np.asarray(dist, dtype=float),
                                "model": "distance", "readout": "zero_shot"}))
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(NC / "results" / "t2_units_predictions.tsv", sep="\t", index=False)
    print(f"wrote {len(out)} rows; unique pairs={out[['variant1','variant2']].drop_duplicates().shape[0]}")


if __name__ == "__main__":
    main()
