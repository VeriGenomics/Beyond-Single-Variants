#!/usr/bin/env python3
"""Step 3: biological-replicate reliability of Siraj pairwise interaction effects.

Data: ENCODE MPRAcount matrices (Tewhey lab) for the Siraj haplotype libraries, aggregated
barcode -> oligo per replicate by 10_aggregate_encode_counts.py. Each (library, cell type)
has 5 plasmid (DNA) replicates and 5-6 independent transfection (RNA) replicates.

Estimator (re-implementation of the MPRAmodel quantities that matter for the interaction):
  per oligo: log2FC = log2(mean_RNA(count/sf) + 0.5) - log2(mean_DNA(count/sf) + 0.5),
             sf = DESeq2 median-of-ratios size factors over all oligos of the file.
             (MPRAmodel's summit shift adds a per-sample constant to log2FC, which cancels in
             the interaction contrast; the NB-GLM log2FC for a 2-group design is the log ratio
             of normalised means up to dispersion weighting.)
  per oligo window: int = lfc(altalt) - lfc(altref) - lfc(refalt) + lfc(refref)
  per pair x cell: inverse-variance weighted mean over windows (all libraries), weights = 1/int_log2SkewSE^2
             from the full data (fixed, identical in every half) = Siraj's independent-window meta (beta2).
Validation: the all-replicate estimate is compared with Siraj's published int_log2Skew / beta2.

Splits (independent per library x cell type; RNA and DNA replicates both partitioned):
  balanced  : 2 vs 2 RNA (3 vs 3 when 6), 2 vs 2 DNA; 50 random splits  (primary)
  one_v_one : 1 vs 1 RNA, 1 vs 1 DNA; 20 splits                          (noise-scaling check)
  disc_eval : discovery 1 RNA + 1 DNA, evaluation halves 2+2 vs 2+2; 20 splits (selection-aware)
Full-estimator reliability via the inverse-replicate-number noise model (generalised Spearman-Brown):
  noise_half = Var(hA - hB)/2,  signal = Cov(hA, hB),  noise_full = noise_half * f,
  f = (replicates per half)/(replicates in full data) (checked against one_v_one scaling),
  R_full = signal / (signal + noise_full).
Outputs: results/parts/replicate_*.tsv, results/units/replicate_split_example.tsv
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_nc import CELL_ORDER, SEED, ci, cluster_index, pearson, spearman  # noqa: E402

NC = (_PT / "siraj_replicates")
U = NC / "results" / "units"
P = NC / "results" / "parts"
CTL = {"k562": "K562", "hepg2": "HepG2", "sknsh": "SK-N-SH", "hct116": "HCT116", "a549": "A549"}
WIN = {"left": "wL", "middle": "wC", "right": "wR"}
HAPS = {"refref": ("R", "R"), "altref": ("A", "R"), "refalt": ("R", "A"), "altalt": ("A", "A")}
N_BAL, N_ONE, N_DISC = 50, 20, 20
N_BOOT = 2000


def load_counts(path: Path):
    df = pd.read_csv(path, sep="\t")
    dna = [c for c in df.columns if c.startswith("plasmid")]
    rna = [c for c in df.columns if c not in dna + ["Oligo", "n_barcodes"]]
    M = df[dna + rna].to_numpy(float)
    names = {}
    for i, o in enumerate(df["Oligo"].astype(str)):
        for part in o.strip("()").split(";"):
            names[part] = i
    return M, len(dna), len(rna), names


def size_factors(M):
    pos = (M > 0).all(axis=1)
    lg = np.log(M[pos])
    geo = lg.mean(axis=1, keepdims=True)
    return np.exp(np.median(lg - geo, axis=0))


def lfc(M, dcols, rcols):
    cols = list(dcols) + list(rcols)
    sf = size_factors(M[:, cols])
    N = M[:, cols] / sf
    nd = len(dcols)
    return np.log2(N[:, nd:].mean(axis=1) + 0.5) - np.log2(N[:, :nd].mean(axis=1) + 0.5)


def oligo_name(row, hap):
    a1, a2 = HAPS[hap]
    v1, v2 = row["v1"].replace("chr", ""), row["v2"].replace("chr", "")
    if row["center_variant"] == "var1":
        center, ca, other, oa = v1, a1, v2, a2
    else:
        center, ca, other, oa = v2, a2, v1, a1
    o = other.split(":")
    return f"{center}:{ca}:{WIN[row['window']]}:Alt_{o[0]}-{o[1]}-{oa}"


def main() -> None:
    rng = np.random.default_rng(SEED)
    P.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(_PAPER / "appendix" / "siraj_replicates" / "encode_count_matrix_manifest.tsv", sep="\t")
    wu = pd.read_csv(U / "window_units.tsv.gz", sep="\t")
    pc = pd.read_csv(U / "pair_cell_units.tsv", sep="\t")
    t2 = pd.read_csv(U / "t2_units.tsv", sep="\t")

    def file_for(lib, ct):
        cl = {v: k for k, v in CTL.items()}[ct]
        key = "OL41_42" if (lib in ("OL41", "OL42") and ct == "K562") else lib
        m = man[(man["library"] == key) & (man["cell_type"] == cl)]
        return None if m.empty else NC / "inputs" / "encode_oligo_counts" / f"{key}_{cl}_{m['file_accession'].iloc[0]}.oligo_counts.tsv.gz"

    wu["file"] = [file_for(l, c) for l, c in zip(wu["library"], wu["cell_type"])]
    wu = wu[wu["file"].notna()].copy()
    # one measurement per (construct, cell type, count file): K562 OL41/OL42 share the combined file
    wu = wu.sort_values("plasmid_sqrt_sum", ascending=False).drop_duplicates(["construct", "cell_type", "file"])

    # ---------------- per-file estimates for every split ----------------
    split_specs = ([("balanced", s) for s in range(N_BAL)] + [("one_v_one", s) for s in range(N_ONE)] +
                   [("disc_eval", s) for s in range(N_DISC)] + [("full", 0)])
    files = sorted(set(wu["file"].astype(str)))
    est = {}  # (kind, s, half) -> array over wu rows
    wu = wu.reset_index(drop=True)
    for k in split_specs:
        for h in ("A", "B", "C", "F"):
            est[(k[0], k[1], h)] = np.full(len(wu), np.nan)
    frac = np.full(len(wu), np.nan)  # f for balanced
    n_missing = 0
    for f in files:
        M, nd, nr, names = load_counts(Path(f))
        rows = wu.index[wu["file"].astype(str) == f]
        idx = np.full((len(rows), 4), -1)
        for j, (_, r) in enumerate(wu.loc[rows].iterrows()):
            for k, hap in enumerate(["refref", "altref", "refalt", "altalt"]):
                idx[j, k] = names.get(oligo_name(r, hap), -1)
        ok = (idx >= 0).all(axis=1)
        n_missing += int((~ok).sum())
        dcols, rcols = np.arange(nd), np.arange(nd, nd + nr)

        def interaction(dsel, rsel):
            l = lfc(M, dsel, rsel)
            out = np.full(len(rows), np.nan)
            ii = idx[ok]
            out[ok] = l[ii[:, 3]] - l[ii[:, 1]] - l[ii[:, 2]] + l[ii[:, 0]]
            return out

        est[("full", 0, "F")][rows] = interaction(dcols, rcols)
        hr, hd = nr // 2, nd // 2
        frac[rows] = 0.5 * (hr / nr + hd / nd)
        fseed = zlib.crc32(Path(f).name.encode())
        frng = np.random.default_rng(SEED + fseed)
        for kind, s in split_specs:
            if kind == "full":
                continue
            pd_, pr = frng.permutation(dcols), frng.permutation(rcols)
            if kind == "balanced":
                est[(kind, s, "A")][rows] = interaction(pd_[:hd], pr[:hr])
                est[(kind, s, "B")][rows] = interaction(pd_[hd:2 * hd], pr[hr:2 * hr])
            elif kind == "one_v_one":
                est[(kind, s, "A")][rows] = interaction(pd_[:1], pr[:1])
                est[(kind, s, "B")][rows] = interaction(pd_[1:2], pr[1:2])
            else:  # discovery 1+1, evaluation 2+2 vs 2+2
                est[(kind, s, "C")][rows] = interaction(pd_[:1], pr[:1])
                est[(kind, s, "A")][rows] = interaction(pd_[1:3], pr[1:3])
                est[(kind, s, "B")][rows] = interaction(pd_[3:5], pr[3:5])
        print(f"{Path(f).name}: windows={len(rows)} mapped={int(ok.sum())} DNA={nd} RNA={nr}", flush=True)
    print(f"windows without all 4 oligos: {n_missing}")

    # ---------------- validation against published window estimates ----------------
    full = est[("full", 0, "F")]
    v = np.isfinite(full)
    val = [{"level": "window", "n": int(v.sum()), "pearson": pearson(full[v], wu.loc[v, "int_log2Skew"]),
            "spearman": spearman(full[v], wu.loc[v, "int_log2Skew"]),
            "median_abs_diff": float(np.median(np.abs(full[v] - wu.loc[v, "int_log2Skew"]))),
            "median_published_se": float(wu.loc[v, "int_log2SkewSE"].median())}]

    # ---------------- pair x cell IVW meta ----------------
    wu["w"] = 1.0 / wu["int_log2SkewSE"] ** 2
    keys = wu["v1"] + "|" + wu["v2"] + "|" + wu["cell_type"]
    kcodes, kuniq = pd.factorize(keys)

    def meta(x):
        ok = np.isfinite(x)
        num = np.bincount(kcodes[ok], weights=(wu["w"].to_numpy() * x)[ok], minlength=len(kuniq))
        den = np.bincount(kcodes[ok], weights=wu["w"].to_numpy()[ok], minlength=len(kuniq))
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den

    units = pd.DataFrame({"key": kuniq})
    units[["v1", "v2", "cell_type"]] = units["key"].str.split("|", expand=True)
    fw = np.bincount(kcodes, weights=wu["w"] * frac, minlength=len(kuniq)) / np.bincount(kcodes, weights=wu["w"], minlength=len(kuniq))
    units["f_half"] = fw
    units = units.merge(pc[["v1", "v2", "cell_type", "beta2", "se2", "se", "beta", "cluster", "is_t2_unit", "recode_sign",
                            "n_oligo", "any_active_update"]], on=["v1", "v2", "cell_type"], how="left")
    units["full"] = meta(full)
    in_trait = units["beta2"].notna() & np.isfinite(units["full"])
    vv = in_trait
    val.append({"level": "pair x cell (IVW meta) vs Siraj beta2", "n": int(vv.sum()),
                "pearson": pearson(units.loc[vv, "full"], units.loc[vv, "beta2"]),
                "spearman": spearman(units.loc[vv, "full"], units.loc[vv, "beta2"]),
                "median_abs_diff": float(np.median(np.abs(units.loc[vv, "full"] - units.loc[vv, "beta2"]))),
                "median_published_se": float(units.loc[vv, "se2"].median())})
    val = pd.DataFrame(val)
    val.to_csv(P / "replicate_validation.tsv", sep="\t", index=False)
    print(val.round(4).to_string())

    U2 = units[in_trait].reset_index(drop=True)
    sel_rows = np.where(in_trait.to_numpy())[0]
    halves = {}
    for kind, s in split_specs:
        if kind == "full":
            continue
        for h in ("A", "B", "C"):
            a = est[(kind, s, h)]
            if np.isfinite(a).any():
                halves[(kind, s, h)] = meta(a)[sel_rows]

    # example split for the scatter figure
    ex = U2[["v1", "v2", "cell_type", "cluster", "is_t2_unit", "recode_sign", "full", "beta2", "se2"]].copy()
    ex["half_A"], ex["half_B"] = halves[("balanced", 0, "A")], halves[("balanced", 0, "B")]
    ex.to_csv(U / "replicate_split_example.tsv", sep="\t", index=False)

    # ---------------- reliability summaries ----------------
    def rel_stats(a, b, f):
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        cov = np.cov(a, b)[0, 1]
        nh = np.var(a - b, ddof=1) / 2
        nf = nh * f
        R = cov / (cov + nf)  # may be negative when no signal is detectable; kept so CIs are honest
        return {"n": int(ok.sum()), "split_pearson": pearson(a, b), "split_spearman": spearman(a, b), "signal_cov": cov,
                "noise_var_half": nh, "noise_var_full": nf, "R_full": R}

    rows_out = []
    pops = {"all candidate pair x cell (trait population)": np.ones(len(U2), bool),
            "T2 143 units - NAIVE (selected on full data, biased)": U2["is_t2_unit"].fillna(False).to_numpy(bool)}
    codes_all = U2["cluster"].to_numpy()
    for popname, pm in pops.items():
        for ct in CELL_ORDER + ["pooled"]:
            m = pm & ((U2["cell_type"] == ct).to_numpy() if ct != "pooled" else True)
            if m.sum() < 10:
                continue
            f = float(np.average(U2.loc[m, "f_half"]))
            per = [rel_stats(halves[("balanced", s, "A")][m], halves[("balanced", s, "B")][m], f) for s in range(N_BAL)]
            per = pd.DataFrame(per)
            # joint uncertainty: locus-cluster bootstrap x random split
            codes, ncl = cluster_index(codes_all[m])
            boot = []
            for b in range(N_BOOT):
                s = b % N_BAL
                w = np.bincount(rng.integers(0, ncl, ncl), minlength=ncl)[codes]
                ii = np.repeat(np.arange(m.sum()), w)
                a, bb = halves[("balanced", s, "A")][m][ii], halves[("balanced", s, "B")][m][ii]
                boot.append(rel_stats(a, bb, f))
            boot = pd.DataFrame(boot)
            row = {"population": popname, "cell_type": ct, "n_units": int(per["n"].iloc[0]), "n_clusters": ncl, "f_half_to_full": f,
                   "n_splits": N_BAL}
            for c in ["split_pearson", "split_spearman", "signal_cov", "noise_var_half", "noise_var_full", "R_full"]:
                row[c] = float(per[c].mean())
                row[f"{c}_split_sd"] = float(per[c].std())
                row[f"{c}_ci_lo"], row[f"{c}_ci_hi"] = ci(boot[c])
            row["pearson_ceiling_full"] = np.sqrt(row["R_full"]) if row["R_full"] > 0 else np.nan
            row["pearson_ceiling_full_ci_lo"] = np.sqrt(max(row["R_full_ci_lo"], 0)) if np.isfinite(row["R_full_ci_lo"]) else np.nan
            row["pearson_ceiling_full_ci_hi"] = np.sqrt(row["R_full_ci_hi"]) if np.isfinite(row["R_full_ci_hi"]) else np.nan
            row["status"] = "resolved" if row["signal_cov_ci_lo"] > 0 else "NOT RESOLVED (signal CI includes 0)"
            # replicate-implied noise vs published SEs (same population)
            row["mean_se2_sq_published_indep"] = float(np.mean(U2.loc[m, "se2"] ** 2))
            row["mean_se_sq_published_corr"] = float(np.mean(U2.loc[m, "se"] ** 2))
            row["k_rep_vs_se2"] = row["noise_var_full"] / row["mean_se2_sq_published_indep"]
            row["k_rep_vs_se"] = row["noise_var_full"] / row["mean_se_sq_published_corr"]
            # noise-scaling check: Var(d) 1v1 / Var(d) balanced should equal (1/1)/(1/h) ~ h
            if popname.startswith("all"):
                v1 = np.mean([np.nanvar(halves[("one_v_one", s, "A")][m] - halves[("one_v_one", s, "B")][m], ddof=1) for s in range(N_ONE)])
                vb = np.mean([np.nanvar(halves[("balanced", s, "A")][m] - halves[("balanced", s, "B")][m], ddof=1) for s in range(N_BAL)])
                row["noise_ratio_1v1_over_balanced"] = v1 / vb
                row["split_pearson_1v1"] = float(np.mean([pearson(*[np.nan_to_num(halves[("one_v_one", s, h)][m]) for h in "AB"]) for s in range(N_ONE)]))
            rows_out.append(row)
    rel = pd.DataFrame(rows_out)
    rel.to_csv(P / "replicate_reliability.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(rel[["population", "cell_type", "n_units", "split_pearson", "split_pearson_ci_lo", "split_pearson_ci_hi", "split_spearman",
                   "R_full", "R_full_ci_lo", "R_full_ci_hi", "pearson_ceiling_full", "k_rep_vs_se2", "k_rep_vs_se", "status"]].round(4).to_string())
        if "noise_ratio_1v1_over_balanced" in rel:
            print(rel[["population", "cell_type", "f_half_to_full", "noise_ratio_1v1_over_balanced", "split_pearson_1v1"]].round(3).to_string())

    # ---------------- T2 units: split-half in both codings (naive; selected on full data) ----------------
    t2m = U2["is_t2_unit"].fillna(False).to_numpy(bool)
    sgn = U2["recode_sign"].to_numpy()
    t2rows = []
    for coding in ["harmonised (ref/alt)", "official (recoded)"]:
        mult = np.ones(len(U2)) if coding.startswith("harm") else sgn
        pr = [pearson(mult[t2m] * halves[("balanced", s, "A")][t2m], mult[t2m] * halves[("balanced", s, "B")][t2m]) for s in range(N_BAL)]
        sr = [spearman(mult[t2m] * halves[("balanced", s, "A")][t2m], mult[t2m] * halves[("balanced", s, "B")][t2m]) for s in range(N_BAL)]
        t2rows.append({"coding": coding, "n": int(t2m.sum()), "split_pearson_mean": np.mean(pr), "split_pearson_sd": np.std(pr),
                       "split_spearman_mean": np.mean(sr), "split_spearman_sd": np.std(sr),
                       "note": "selected on the full data (which contains both halves): split-half agreement is inflated by selection"})

    # ---------------- discovery / evaluation partition (selection-aware replicate check) ----------------
    disc = []
    se2 = U2["se2"].to_numpy()
    n_ol = U2["n_oligo"].to_numpy()
    act = U2["any_active_update"].astype(bool).to_numpy()
    pair_ids = pd.factorize(U2["v1"] + "|" + U2["v2"])[0]
    for s in range(N_DISC):
        d = halves[("disc_eval", s, "C")]
        z = d / (se2 * np.sqrt(1.0 / (U2["f_half"].to_numpy() * 0.5)))  # rough SE for a 1+1 replicate estimate
        ok = np.isfinite(d) & (np.abs(d) > 0.25) & (n_ol > 1) & act
        cand = pd.DataFrame({"i": np.where(ok)[0], "az": np.abs(z[ok]), "pair": pair_ids[ok]}).sort_values("az", ascending=False)
        cand = cand.drop_duplicates("pair").head(180)
        ii = cand["i"].to_numpy()
        a, b = halves[("disc_eval", s, "A")][ii], halves[("disc_eval", s, "B")][ii]
        st = rel_stats(a, b, float(np.mean(U2["f_half"].to_numpy()[ii])))
        disc.append({"split": s, "n_selected": len(ii), **st,
                     "overlap_with_T2_units": int(t2m[ii].sum())})
    disc = pd.DataFrame(disc)
    t2rows.append({"coding": "harmonised (ref/alt)", "n": int(disc["n_selected"].median()),
                   "split_pearson_mean": disc["split_pearson"].mean(), "split_pearson_sd": disc["split_pearson"].std(),
                   "split_spearman_mean": disc["split_spearman"].mean(), "split_spearman_sd": disc["split_spearman"].std(),
                   "note": (f"discovery/evaluation partition: top-180 pairs selected on 1 RNA + 1 DNA replicate, reliability measured "
                            f"between two disjoint 2+2 replicate halves (unbiased for this selected set); R_full={disc['R_full'].mean():.3f}; "
                            f"mean overlap with the 143 T2 units {disc['overlap_with_T2_units'].mean():.1f}")})
    pd.DataFrame(t2rows).to_csv(P / "replicate_t2_and_selection.tsv", sep="\t", index=False)
    disc.to_csv(P / "replicate_discovery_eval_splits.tsv", sep="\t", index=False)
    print(pd.DataFrame(t2rows).round(4).to_string())


if __name__ == "__main__":
    main()
