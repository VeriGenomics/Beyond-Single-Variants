#!/usr/bin/env python3
"""Prove validate_embedding_format.py has power: build a valid fixture, then break it one way
at a time and confirm the corresponding check fails. A validator that only ever passes is
indistinguishable from one that tests nothing."""
from __future__ import annotations
import json, subprocess, sys, shutil
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRATCH = ROOT / "tmp" / "fmtval"
SINGLE = ["variant_id","cell_type_if_relevant","group_id","fold","ref","alt",
          "experimental_effect","qc_pass","embedding_file","embedding_row"]

def build(root: Path, n=40, dim=16):
    """A minimal but *real* fixture: variant ids and folds taken from the frozen Siraj splits."""
    splits = pd.read_csv(ROOT/"splits/siraj_probe_folds.tsv", sep="\t", nrows=5000)
    splits = splits.loc[splits.has_single_variant_label].head(n)
    d = root/"embeddings/testmodel/siraj"; d.mkdir(parents=True, exist_ok=True)
    (root/"splits").mkdir(exist_ok=True); (root/"labels").mkdir(exist_ok=True); (root/"qc").mkdir(exist_ok=True)
    shutil.copy(ROOT/"splits/siraj_probe_folds.tsv", root/"splits/siraj_probe_folds.tsv")
    np.save(d/"delta_z.npy", np.random.default_rng(0).normal(size=(n,dim)).astype(np.float32))
    pd.DataFrame({"variant_id":splits.variant_id.values,"cell_type_if_relevant":"K562",
                  "group_id":splits.locus_group.values,"fold":splits.fold.values,
                  "ref":"A","alt":"G","experimental_effect":0.1,"qc_pass":True,
                  "embedding_file":"delta_z.npy","embedding_row":np.arange(n)})[SINGLE].to_csv(
        d/"single_variant_metadata.tsv.gz", sep="\t", index=False)
    return d

def run(root):
    p = subprocess.run([sys.executable, str(HERE/"validate_embedding_format.py"),
                        "--model","testmodel","--dataset","siraj","--root",str(root)],
                       capture_output=True, text=True)
    j = json.loads((root/"qc/format_validation_testmodel_siraj.json").read_text())
    return j["status"], {c["check"]: c["passed"] for c in j["checks"]}

def mutate(name, fn):
    root = SCRATCH/name
    if root.exists(): shutil.rmtree(root)
    root.mkdir(parents=True)
    d = build(root)
    fn(d)
    return run(root)

if SCRATCH.exists(): shutil.rmtree(SCRATCH)
SCRATCH.mkdir(parents=True)

ok = []
status, checks = mutate("valid", lambda d: None)
ok.append(("valid fixture passes", status == "PASS", status))

def wrong_dtype(d):
    np.save(d/"delta_z.npy", np.load(d/"delta_z.npy").astype(np.float64))
status, checks = mutate("float64", wrong_dtype)
ok.append(("float64 arrays rejected", status=="FAIL" and not checks["single: arrays are float32"], status))

def nonfinite(d):
    a = np.load(d/"delta_z.npy"); a[3,0] = np.nan; np.save(d/"delta_z.npy", a)
status, checks = mutate("nan", nonfinite)
ok.append(("NaN vectors rejected", status=="FAIL" and not checks["single: sampled vectors are finite (no NaN/Inf)"], status))

def bad_row(d):
    m = pd.read_csv(d/"single_variant_metadata.tsv.gz", sep="\t")
    m.loc[0,"embedding_row"] = 9999
    m.to_csv(d/"single_variant_metadata.tsv.gz", sep="\t", index=False)
status, checks = mutate("oob", bad_row)
ok.append(("out-of-range embedding_row rejected", status=="FAIL" and not checks["single: every embedding_row is in range"], status))

def wrong_fold(d):
    m = pd.read_csv(d/"single_variant_metadata.tsv.gz", sep="\t")
    m["fold"] = (m["fold"] + 1) % 5
    m.to_csv(d/"single_variant_metadata.tsv.gz", sep="\t", index=False)
status, checks = mutate("fold", wrong_fold)
ok.append(("fold contradicting frozen splits rejected", status=="FAIL" and not checks["single: fold matches the frozen fold"], status))

def unknown_variant(d):
    m = pd.read_csv(d/"single_variant_metadata.tsv.gz", sep="\t")
    m.loc[0,"variant_id"] = "chrZ:1:A:G"
    m.to_csv(d/"single_variant_metadata.tsv.gz", sep="\t", index=False)
status, checks = mutate("unknown", unknown_variant)
ok.append(("variant absent from frozen splits rejected", status=="FAIL" and not checks["single: every variant_id exists in the frozen split manifest"], status))

def missing_file(d):
    (d/"delta_z.npy").unlink()
status, checks = mutate("missing", missing_file)
ok.append(("missing array file rejected", status=="FAIL", status))

def dup_address(d):
    m = pd.read_csv(d/"single_variant_metadata.tsv.gz", sep="\t")
    m.loc[1,"embedding_row"] = m.loc[0,"embedding_row"]
    m.to_csv(d/"single_variant_metadata.tsv.gz", sep="\t", index=False)
status, checks = mutate("dup", dup_address)
ok.append(("duplicate (file,row) address rejected", status=="FAIL" and not checks["single: no two rows share one (file, row, cell_type) address"], status))

def legit_cell_expansion(d):
    """Five rows per embedding row, differing only by cell type: the CORRECT Siraj design.
    Must pass -- a validator that rejects this would block the real dataset."""
    m = pd.read_csv(d/"single_variant_metadata.tsv.gz", sep="\t")
    out = []
    for ct in ["A549","HCT116","HepG2","K562","SK-N-SH"]:
        c = m.copy(); c["cell_type_if_relevant"] = ct; out.append(c)
    pd.concat(out).to_csv(d/"single_variant_metadata.tsv.gz", sep="\t", index=False)
status, checks = mutate("cellexp", legit_cell_expansion)
ok.append(("legitimate 5-cell-type expansion accepted", status=="PASS", status))

def same_cell_twice(d):
    """The same cell type twice at one address IS a writer bug and must still be caught."""
    m = pd.read_csv(d/"single_variant_metadata.tsv.gz", sep="\t")
    pd.concat([m, m.head(1)]).to_csv(d/"single_variant_metadata.tsv.gz", sep="\t", index=False)
status, checks = mutate("samecell", same_cell_twice)
ok.append(("duplicate (file,row,cell_type) still rejected",
           status=="FAIL" and not checks["single: no two rows share one (file, row, cell_type) address"], status))

def bad_columns(d):
    m = pd.read_csv(d/"single_variant_metadata.tsv.gz", sep="\t").rename(columns={"qc_pass":"QC"})
    m.to_csv(d/"single_variant_metadata.tsv.gz", sep="\t", index=False)
status, checks = mutate("cols", bad_columns)
ok.append(("wrong column names rejected", status=="FAIL" and not checks["single: exact column set"], status))

print()
for name, passed, st in ok:
    print(f"  [{'PASS' if passed else 'FAIL'}] {name} (validator said {st})")
bad = [n for n,p,_ in ok if not p]
print(f"\n{len(ok)-len(bad)}/{len(ok)} power checks passed")
shutil.rmtree(SCRATCH, ignore_errors=True)
if bad: sys.exit(1)
print("VALIDATOR HAS POWER")
