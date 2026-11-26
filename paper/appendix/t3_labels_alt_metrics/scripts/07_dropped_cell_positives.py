#!/usr/bin/env python3
"""Siraj pairs flagged non-additive ONLY in a cell type that the common-set coverage filter
(paper/analysis/scripts/00_build_common_sets.py::build_pairs, per pair x cell) removed.
These are labelled negative in T3. Reports T3 AUROC/AP with them as-is, relabelled positive, or excluded.
Output: results/t3_dropped_cell_positives.tsv, results/t3_dropped_cell_positives_auroc.tsv"""
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/

import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
G=str((_PT / "t3_labels_alt_metrics"))+"/"
CTN={"HEPG2":"HepG2","HepG2":"HepG2","SKNSH":"SK-N-SH","SK-N-SH":"SK-N-SH","K562":"K562","HCT116":"HCT116","A549":"A549"}
sk=lambda a,b:"|".join(sorted((a,b)))
bc=pd.read_csv(G+"results/t3_pair_cell_zs_siraj.tsv",sep="\t"); bc["cell_type"]=bc.cell_type.map(CTN)
P=pd.read_csv(G+"results/t3_pair_scores_siraj.tsv",sep="\t")
P["sk"]=[sk(a,b) for a,b in zip(P.variant1,P.variant2)]
bcell=set(zip([sk(a,b) for a,b in zip(bc.variant1,bc.variant2)],bc.cell_type))
pt=pd.read_csv(str(_PROJECT_ROOT / "siraj_pair_level_table.hg38.tsv"),sep="\t",low_memory=False); pt["cell_type"]=pt.cell_type.map(CTN)
pt["sk"]=[sk(a,b) for a,b in zip(pt.variant1,pt.variant2)]
pt["flag"]=pt.siraj_non_additive_flag.astype(str).str.lower().eq("true")
pt["inb"]=[(k,c) in bcell for k,c in zip(pt.sk,pt.cell_type)]
sub=pt[pt.sk.isin(P.sk)]
print("benchmark pairs matched:",sub.sk.nunique(),"/",len(P))
fa=sub.groupby("sk").flag.any(); fb=sub[sub.inb].groupby("sk").flag.any().reindex(fa.index,fill_value=False)
P["flag_all"]=P.sk.map(fa).fillna(False).astype(bool); P["flag_bench"]=P.sk.map(fb).fillna(False).astype(bool)
print(pd.crosstab(P.label,[P.flag_all,P.flag_bench]))
st=pd.read_csv(G+"results/siraj_pair_strata.tsv",sep="\t")[["pkey","stratum","n_active_cells"]]; P=P.merge(st,on="pkey",how="left"); six=P[P.flag_all & ~P.label]
print("relabel candidates:",len(six)); print(six[["sk","stratum","n_active_cells"]].to_string(index=False))
sys.path.insert(0,str(_Path(__file__).resolve().parent)); from lib_gk import PREDICTORS
y0=P.label.to_numpy(bool); y1=y0|P.flag_all.to_numpy(bool); keep=~(P.flag_all&~P.label).to_numpy(bool)
rows=[]
for r in ["zs","lp"]:
  for p in PREDICTORS:
    s=P[f"{r}_{p}"].to_numpy()
    rows.append(dict(readout=r,pred=p,auc=roc_auc_score(y0,s),auc_relab=roc_auc_score(y1,s),auc_drop=roc_auc_score(y0[keep],s[keep]),
      ap=average_precision_score(y0,s),ap_relab=average_precision_score(y1,s),
      rank_pct_of_six=np.round([ (s<v).mean()*100 for v in s[(y1&~y0)]],0).tolist()))
d=pd.DataFrame(rows); d["d_auc"]=d.auc_relab-d.auc; d["d_ap"]=d.ap_relab-d.ap
pd.set_option("display.width",250); print(d.round(4).to_string(index=False))
six[["sk","stratum","n_active_cells"]].merge(pt[pt.flag][["sk","cell_type","mpra_epsilon"]],on="sk").to_csv(G+"results/t3_dropped_cell_positives.tsv",sep="\t",index=False)
d.to_csv(G+"results/t3_dropped_cell_positives_auroc.tsv",sep="\t",index=False)
