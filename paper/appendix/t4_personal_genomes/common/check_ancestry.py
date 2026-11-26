"""Ancestry labels from 1000G sample IDs (GEUVADIS: YRI = NA18xxx/NA19xxx; EUR = CEU/FIN/GBR/TSI), checked
against genotype burden (mean variants per haplotype over the 300 AlphaGenome windows)."""
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/

import pandas as pd
b = pd.read_csv(str(_PT / "t4_personal_genomes/common/results/per_individual_cis_pair_burden.tsv.gz"), sep="\t")
b = b[b["model"] == "alphagenome"]
s = b.groupby("sample_id")[["n_hap0", "n_hap1"]].sum().sum(1) / (2 * b["gene_id"].nunique())
d = pd.DataFrame({"sample_id": s.index, "mean_variants_per_haplotype_ag": s.to_numpy()})
d["ancestry_from_id"] = d["sample_id"].str[:4].isin(["NA18", "NA19"]).map({True: "YRI", False: "EUR"})
d["genome_burden_z"] = (d["mean_variants_per_haplotype_ag"] - d["mean_variants_per_haplotype_ag"].mean()) / d["mean_variants_per_haplotype_ag"].std()
print(d.groupby("ancestry_from_id")["mean_variants_per_haplotype_ag"].describe())
d.to_csv(str(_PT / "t4_personal_genomes/common/results/individual_ancestry.tsv"), sep="\t", index=False)
