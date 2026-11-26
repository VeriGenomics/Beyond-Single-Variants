"""Prespecified Exp-4 detection criterion applied to the real T4 data: one-sided Wilcoxon signed-rank of
per-gene delta rho > 0 across the 300 genes (and the CV dR2 criterion from Exp 2)."""
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/

import pandas as pd
from scipy.stats import wilcoxon
B = str(_PT / "t4_personal_genomes")
s = pd.read_csv(str(_PROJECT_ROOT / "sasse2023_fig1c_reproduction/pilot_results/final/all5_gene_summary.tsv"), sep="\t")
g = set(pd.read_csv(str(_PROJECT_ROOT / "sasse2023_fig1c_reproduction/pilot_results/final/figure6_common_300_genes.tsv"), sep="\t")["gene_id"])
e2 = pd.read_csv(f"{B}/03_incremental_value/results/exp2_per_gene_cv_performance.csv")
rows = []
for m, d in s[s["gene_id"].isin(g)].groupby("model"):
    rows.append({"model": m, "n_genes": len(d), "median_delta_rho": d["delta_rho"].median(),
                 "wilcoxon_p_delta_rho_gt_0": wilcoxon(d["delta_rho"], alternative="greater").pvalue,
                 "wilcoxon_p_delta_rho_two_sided": wilcoxon(d["delta_rho"]).pvalue})
out = pd.DataFrame(rows)
out.to_csv(f"{B}/common/results/realdata_delta_rho_wilcoxon.csv", index=False)
print(out.to_string())
