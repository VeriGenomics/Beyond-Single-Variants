#!/usr/bin/env python3
"""Appendix E.6 (part 2): how reproducible are T3 labels, and what AUROC can an independent re-measurement reach?

Biological replicates (ENCODE MPRAcount, Tewhey lab; see siraj_replicates/) are split 2v2 RNA x 2v2 DNA
(20 balanced splits, same estimator as siraj_replicates/05). For each split and each direction (A->B, B->A):
  labels   : Siraj's rule re-applied on the discovery half, independent-window meta (beta2 type):
             active (full-data gate) AND |eps_half| > 0.25 AND BH q < 0.05 AND n_oligo > 1; pair = any benchmark cell.
             SE of a half = se2 / sqrt(f_half) (f_half = replicate fraction, as in siraj_replicates/05).
  oracle   : rank pairs by the OTHER half's max |eps| over the pair's benchmark cells (the model aggregator)
             -> "replicate oracle" AUROC = detection ceiling for a predictor that knows the true interaction up to
             half-replicate measurement noise; also |eps| x activity gate.
  models   : AUROC of each model's T3 score against the same half-derived labels on the same pairs.
  agreement: pair-level Cohen kappa / Jaccard between the two halves' calls; overlap with the official labels.
Restricted to canonical pairs whose benchmark cells all have replicate counts (A549 count matrices unresolved).
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import importlib.util
import zlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_gk import PREDICTORS, auroc  # noqa: E402

D = (_PT / "t3_labels_alt_metrics")
R = D / "results"
NC = Path(str(_PT / "siraj_replicates"))
spec = importlib.util.spec_from_file_location("nc05", (_PAPER / "appendix" / "siraj_replicates" / "scripts") / "05_replicate_split_half.py")
nc05 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nc05)
N_SPLIT = 20
SEED = 20261110


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    o = np.argsort(pv)
    r = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty_like(pv)
    out[o] = np.minimum(r, 1)
    q[ok] = out
    return q


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe))


def main() -> None:
    man = pd.read_csv(_PAPER / "appendix" / "siraj_replicates" / "encode_count_matrix_manifest.tsv", sep="\t")
    wu = pd.read_csv(NC / "results/units/window_units.tsv.gz", sep="\t")
    pc = pd.read_csv(NC / "results/units/pair_cell_units.tsv", sep="\t")
    # activity gate = ANY over Siraj window rows (written by 02_label_strata.py), not the first row
    anyrow = pd.read_csv(R / "siraj_pair_cell_activity_anyrow.tsv", sep="\t")[["v1", "v2", "cell_type", "any_active_update"]]
    pc = pc.drop(columns=["any_active_update"]).merge(anyrow, on=["v1", "v2", "cell_type"], how="left", validate="one_to_one")
    assert pc["any_active_update"].notna().all()
    CTL = nc05.CTL

    def file_for(lib, ct):
        cl = {v: k for k, v in CTL.items()}[ct]
        key = "OL41_42" if (lib in ("OL41", "OL42") and ct == "K562") else lib
        mm = man[(man["library"] == key) & (man["cell_type"] == cl)]
        return None if mm.empty else str(NC / "inputs" / "encode_oligo_counts" / f"{key}_{cl}_{mm['file_accession'].iloc[0]}.oligo_counts.tsv.gz")

    wu["file"] = [file_for(l, c) for l, c in zip(wu["library"], wu["cell_type"])]
    wu = wu[wu["file"].notna()].copy()
    wu = wu.sort_values("plasmid_sqrt_sum", ascending=False).drop_duplicates(["construct", "cell_type", "file"]).reset_index(drop=True)
    est = {(s, h): np.full(len(wu), np.nan) for s in range(N_SPLIT) for h in "AB"}
    frac = np.full(len(wu), np.nan)
    for f in sorted(set(wu["file"])):
        M, nd, nr, names = nc05.load_counts(Path(f))
        rows = wu.index[wu["file"] == f]
        idx = np.array([[names.get(nc05.oligo_name(r, hp), -1) for hp in ["refref", "altref", "refalt", "altalt"]]
                        for _, r in wu.loc[rows].iterrows()])
        ok = (idx >= 0).all(axis=1)
        hr, hd = nr // 2, nd // 2
        frac[rows] = 0.5 * (hr / nr + hd / nd)
        rng = np.random.default_rng(SEED + zlib.crc32(Path(f).name.encode()))
        for s in range(N_SPLIT):
            pdna, prna = rng.permutation(nd), rng.permutation(np.arange(nd, nd + nr))
            for h, (dsel, rsel) in {"A": (pdna[:hd], prna[:hr]), "B": (pdna[hd:2 * hd], prna[hr:2 * hr])}.items():
                l = nc05.lfc(M, dsel, rsel)
                out = np.full(len(rows), np.nan)
                ii = idx[ok]
                out[ok] = l[ii[:, 3]] - l[ii[:, 1]] - l[ii[:, 2]] + l[ii[:, 0]]
                est[(s, h)][rows] = out
        print(f"{Path(f).name}: windows={len(rows)} mapped={int(ok.sum())}", flush=True)

    # IVW meta per pair x cell, fixed full-data weights (= Siraj beta2 estimator)
    wu["w"] = 1.0 / wu["int_log2SkewSE"] ** 2
    keys = wu["v1"] + "|" + wu["v2"] + "|" + wu["cell_type"]
    kc, ku = pd.factorize(keys)

    def meta(x):
        ok = np.isfinite(x)
        num = np.bincount(kc[ok], weights=(wu["w"].to_numpy() * x)[ok], minlength=len(ku))
        den = np.bincount(kc[ok], weights=wu["w"].to_numpy()[ok], minlength=len(ku))
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den
    fh = np.bincount(kc, weights=wu["w"] * frac, minlength=len(ku)) / np.bincount(kc, weights=wu["w"], minlength=len(ku))
    units = pd.DataFrame({"key": ku, "f_half": fh})
    pc["key"] = pc["v1"] + "|" + pc["v2"] + "|" + pc["cell_type"]
    U = pc[["key", "v1", "v2", "cell_type", "beta2", "se2", "n_oligo", "any_active_update"]].merge(units, on="key", how="left")
    half = {k: pd.Series(meta(v), index=ku).reindex(U["key"]).to_numpy() for k, v in est.items()}

    # canonical rows -> pc keys (same mapping as 02)
    strata = pd.read_csv(R / "siraj_pair_strata.tsv", sep="\t")
    cell = pd.read_csv(R / "t3_pair_cell_zs_siraj.tsv", sep="\t")
    pt = pd.read_csv(Path(str(_PROJECT_ROOT / "siraj_pair_level_table.hg38.tsv")), sep="\t",
                     usecols=["variant1", "variant2", "variant1_hg19", "variant2_hg19"]).drop_duplicates()
    h19 = {}
    for a, b, a1, b1 in pt.itertuples(index=False):
        h19[a], h19[b] = a1, b1
    CTN = {"HEPG2": "HepG2", "HepG2": "HepG2", "SKNSH": "SK-N-SH", "SK-N-SH": "SK-N-SH", "K562": "K562", "HCT116": "HCT116", "A549": "A549"}
    cell["ct"] = cell["cell_type"].map(CTN)
    ukey = {("|".join(sorted((a, b))) + "|" + c): i for i, (a, b, c) in enumerate(zip(U["v1"], U["v2"], U["cell_type"]))}
    cell["u"] = [ukey.get("|".join(sorted((h19[a], h19[b]))) + "|" + c, -1) for a, b, c in zip(cell["variant1"], cell["variant2"], cell["ct"])]
    assert (cell["u"] >= 0).all()
    has = np.isfinite(half[(0, "A")])[cell["u"].to_numpy()]
    ok_pairs = cell.assign(has=has).groupby("pkey")["has"].all()
    keep_pairs = set(ok_pairs[ok_pairs].index)
    cell = cell[cell["pkey"].isin(keep_pairs)].reset_index(drop=True)
    P = strata[strata["pkey"].isin(keep_pairs)].reset_index(drop=True)
    print(f"pairs with replicate data in all benchmark cells: {len(P)} of {len(strata)}; official positives {int(P['label'].sum())}")
    pcode, puniq = pd.factorize(cell["pkey"])
    order = pd.Index(puniq).get_indexer(P["pkey"])
    u = cell["u"].to_numpy()
    act = U["any_active_update"].astype(bool).to_numpy()
    se_half = (U["se2"] / np.sqrt(U["f_half"])).to_numpy()
    nol = U["n_oligo"].to_numpy()

    def pair_any(x):
        return np.bincount(pcode, weights=x[u].astype(float), minlength=len(puniq))[order] > 0

    def pair_max(x):
        out = np.full(len(puniq), -np.inf)
        np.maximum.at(out, pcode, x[u])
        return out[order]

    act_pair = pair_any(act)
    y_off = P["label"].to_numpy(bool)
    rows, agree = [], []
    n_off = int(y_off.sum())

    def topn_labels(b):
        """Prevalence-matched half labels: the n_off pairs with the largest max |z| among cells passing
        activity gate, |eps| > 0.25 and n_oligo > 1 (same selection as siraj_replicates/05 disc_eval)."""
        z = np.where(act & (np.abs(b) > 0.25) & (nol > 1), np.abs(b / se_half), -np.inf)
        pz = pair_max(z)
        lab = np.zeros(len(pz), bool)
        lab[np.argsort(-pz, kind="mergesort")[:n_off]] = True
        return lab & np.isfinite(pz)

    for s in range(N_SPLIT):
        calls, calls_n = {}, {}
        for h in "AB":
            b = half[(s, h)]
            q = bh(2 * norm.sf(np.abs(b / se_half)))
            calls[h] = pair_any(act & (np.abs(b) > 0.25) & (q < 0.05) & (nol > 1))
            calls_n[h] = topn_labels(b)
        for disc, ev in [("A", "B"), ("B", "A")]:
            y = calls_n[disc]
            b = np.abs(half[(s, ev)])
            for name, v in {"oracle |eps| other half": pair_max(b),
                            "oracle |eps| other half x activity gate": pair_max(np.where(act, b, 0.0)),
                            "oracle |z| other half": pair_max(b / se_half)}.items():
                rows.append(dict(label_set="prevalence-matched", split=s, direction=f"{disc}->{ev}", readout="replicate",
                                 predictor=name, n_pos=int(y.sum()), n=len(y), auroc=auroc(y, v)))
            for r in ("zs", "lp"):
                for p in PREDICTORS:
                    rows.append(dict(label_set="prevalence-matched", split=s, direction=f"{disc}->{ev}", readout=r, predictor=p,
                                     n_pos=int(y.sum()), n=len(y), auroc=auroc(y, P[f"{r}_{p}"].to_numpy())))
        agree.append(dict(label_set="prevalence-matched", split=s, n_pos_A=int(calls_n["A"].sum()), n_pos_B=int(calls_n["B"].sum()),
                          kappa_A_B=kappa(calls_n["A"], calls_n["B"]),
                          jaccard_A_B=float((calls_n["A"] & calls_n["B"]).sum() / (calls_n["A"] | calls_n["B"]).sum()),
                          replication_A_in_B=float((calls_n["A"] & calls_n["B"]).sum() / calls_n["A"].sum()),
                          frac_official_pos_called_A=float((calls_n["A"] & y_off).sum() / y_off.sum()),
                          frac_A_pos_official=float((calls_n["A"] & y_off).sum() / calls_n["A"].sum())))
        agree.append(dict(label_set="significance rule", split=s, n_pos_A=int(calls["A"].sum()), n_pos_B=int(calls["B"].sum()),
                          kappa_A_B=kappa(calls["A"], calls["B"]),
                          jaccard_A_B=float((calls["A"] & calls["B"]).sum() / (calls["A"] | calls["B"]).sum()),
                          replication_A_in_B=float((calls["A"] & calls["B"]).sum() / calls["A"].sum()),
                          frac_official_pos_called_A=float((calls["A"] & y_off).sum() / y_off.sum()),
                          frac_A_pos_official=float((calls["A"] & y_off).sum() / calls["A"].sum())))
        for disc, ev in [("A", "B"), ("B", "A")]:
            y = calls[disc]
            b = np.abs(half[(s, ev)])
            sc = {"oracle |eps| other half": pair_max(b),
                  "oracle |eps| other half x activity gate": pair_max(np.where(act, b, 0.0)),
                  "oracle |z| other half": pair_max(b / se_half)}
            for name, v in sc.items():
                rows.append(dict(label_set="significance rule", split=s, direction=f"{disc}->{ev}", readout="replicate", predictor=name,
                                 n_pos=int(y.sum()), n=len(y), auroc=auroc(y, v)))
            for r in ("zs", "lp"):
                for p in PREDICTORS:
                    rows.append(dict(label_set="significance rule", split=s, direction=f"{disc}->{ev}", readout=r, predictor=p, n_pos=int(y.sum()), n=len(y),
                                     auroc=auroc(y, P[f"{r}_{p}"].to_numpy())))
                    # same model against these labels with an activity oracle (inactive pairs scored 0)
                    rows.append(dict(label_set="significance rule", split=s, direction=f"{disc}->{ev}", readout=r, predictor=f"{p} x activity gate",
                                     n_pos=int(y.sum()), n=len(y), auroc=auroc(y, np.where(act_pair, P[f"{r}_{p}"].to_numpy(), -1.0))))
    rows = pd.DataFrame(rows)
    agree = pd.DataFrame(agree)
    rows.to_csv(R / "replicate_label_ceiling_splits.tsv", sep="\t", index=False)
    agree.to_csv(R / "replicate_label_agreement_splits.tsv", sep="\t", index=False)
    summ = rows.groupby(["label_set", "readout", "predictor"])["auroc"].agg(mean="mean", lo=lambda x: np.percentile(x, 2.5),
                                                                  hi=lambda x: np.percentile(x, 97.5)).reset_index()
    summ.to_csv(R / "replicate_label_ceiling_summary.tsv", sep="\t", index=False)
    # official labels with gate: models AUROC on this pair subset + gate oracle, for reference
    ref = []
    for r in ("zs", "lp"):
        for p in PREDICTORS:
            ref.append(dict(readout=r, predictor=p, auroc_official_labels_subset=auroc(y_off, P[f"{r}_{p}"].to_numpy()),
                            auroc_official_labels_subset_x_gate=auroc(y_off, np.where(act_pair, P[f"{r}_{p}"].to_numpy(), -1.0))))
    pd.DataFrame(ref).to_csv(R / "official_labels_activity_gate_auroc.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(agree.groupby("label_set").mean(numeric_only=True).round(3).T.to_string())
        print(summ.round(3).to_string(index=False))
        print(pd.DataFrame(ref).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
