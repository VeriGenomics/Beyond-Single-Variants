#!/usr/bin/env python3
"""T4 (GEUVADIS personal genomes) initial QC.

Read-only with respect to every existing file. No model inference. Writes only to
t4_personal_genomes/01_initial_qc/.

Sections
  1. Reproduce Table F1 (a) from the stored gene summary, as the paper did, and
     (b) by recomputing every per-gene Spearman from the per-individual predictions
     and the GEUVADIS expression matrix. Also re-merges the raw GPU shards and
     checks that they equal the merged per-individual table.
  2. Haplotype / additive construction:
     2a identities on the stored predictions for all 300 genes,
     2b an independent VCF + hg19 re-derivation on a sample of genes,
     2c Enformer parity with Huang et al.'s released personal predictions.
  3. Evaluation consistency (samples, genes, Delta rho, missing/constant values).
  4. Descriptive full-vs-additive summary.
"""

from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


# scipy before pandas in these envs (see sasse2023 statistical_analysis.py)
from scipy.stats import pearsonr, spearmanr  # noqa: E402

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

SG = Path(str(_PROJECT_ROOT / "sasse2023_fig1c_reproduction"))
OUT = Path(str(_PT / "t4_personal_genomes/01_initial_qc"))
RES = OUT / "results"

MODELS = ["enformer", "borzoi", "alphagenome", "nt", "evo2"]  # Table F1 order
LABEL = {"enformer": "Enformer", "borzoi": "Borzoi", "alphagenome": "AlphaGenome", "nt": "NT", "evo2": "Evo 2"}
WIDTH = {"enformer": 393_216, "borzoi": 524_288, "alphagenome": 131_072, "evo2": 16_384, "nt": 12_282}
RAW_DIRS = {
    "enformer": ["pilot_results/raw", "pilot_results/raw_confirmatory"],
    "borzoi": ["pilot_results/raw", "pilot_results/raw_confirmatory"],
    "alphagenome": ["pilot_results/raw", "pilot_results/raw_confirmatory"],
    "nt": ["pilot_results/raw_nt"],
    "evo2": ["pilot_results/raw_evo2"],
}
# Submitted paper, Appendix Table F1 (and Section 5.4 text).
PAPER_F1 = {
    "enformer":    dict(median_rho_full=0.038, median_rho_add=0.044, median_delta_rho=-0.002, n_delta_pos=142, pct_delta_pos=47.3, spearman_rho_full_vs_rho_add=0.852),
    "borzoi":      dict(median_rho_full=0.026, median_rho_add=0.036, median_delta_rho=0.002,  n_delta_pos=161, pct_delta_pos=53.7, spearman_rho_full_vs_rho_add=0.872),
    "alphagenome": dict(median_rho_full=0.071, median_rho_add=0.076, median_delta_rho=0.001,  n_delta_pos=155, pct_delta_pos=51.7, spearman_rho_full_vs_rho_add=0.951),
    "nt":          dict(median_rho_full=0.004, median_rho_add=0.003, median_delta_rho=0.000,  n_delta_pos=153, pct_delta_pos=51.0, spearman_rho_full_vs_rho_add=0.992),
    "evo2":        dict(median_rho_full=0.011, median_rho_add=0.008, median_delta_rho=-0.001, n_delta_pos=146, pct_delta_pos=48.7, spearman_rho_full_vs_rho_add=0.642),
}
HG19_LEN = {  # UCSC hg19 autosome lengths (GRCh38 chr1 would be 248,956,422)
    "chr1": 249250621, "chr2": 243199373, "chr3": 198022430, "chr4": 191154276, "chr5": 180915260,
    "chr6": 171115067, "chr7": 159138663, "chr8": 146364022, "chr9": 141213431, "chr10": 135534747,
    "chr11": 135006516, "chr12": 133851895, "chr13": 115169878, "chr14": 107349540, "chr15": 102531392,
    "chr16": 90354753, "chr17": 81195210, "chr18": 78077248, "chr19": 59128983, "chr20": 63025520,
    "chr21": 48129895, "chr22": 51304566,
}
N_SAMPLE_GENES_PER_QUARTILE = 3

CHECKS: list[dict] = []


def check(section: str, name: str, ok: bool, detail: str) -> None:
    CHECKS.append({"section": section, "check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {section} | {name} | {detail}", flush=True)


def note(section: str, name: str, detail: str) -> None:
    CHECKS.append({"section": section, "check": name, "status": "INFO", "detail": detail})
    print(f"[INFO] {section} | {name} | {detail}", flush=True)


# --------------------------------------------------------------------------- inputs
def load_inputs():
    genes300 = pd.read_csv(SG / "pilot_results/final/figure6_common_300_genes.tsv", sep="\t", dtype={"chromosome": str})
    summary = pd.read_csv(SG / "pilot_results/final/all5_gene_summary.tsv", sep="\t")
    per_ind = pd.read_csv(SG / "pilot_results/final/all5_per_individual.tsv.gz", sep="\t")
    expr = pd.read_csv(SG / "expression/geuvadis_peer_normalized.csv", index_col=0)
    genes_all = pd.read_csv(SG / "manifests/genes.tsv", sep="\t", dtype={"chromosome": str})
    samples = [s.strip() for s in (SG / "source_repo/consensus/samples.txt").read_text().splitlines() if s.strip()]
    return genes300, summary, per_ind, expr, genes_all, samples


def expr_key_map(genes_all: pd.DataFrame) -> dict[str, str]:
    g = genes_all.dropna(subset=["gene_symbol"])
    return dict(zip(g["gene_id"], g["gene_symbol"].astype(str).str.lower()))


def f1_metrics(g: pd.DataFrame) -> dict:
    d = g["rho_full"] - g["rho_add"]
    return {
        "n_genes": int(g["gene_id"].nunique()),
        "median_rho_full": float(g["rho_full"].median()),
        "median_rho_add": float(g["rho_add"].median()),
        "median_delta_rho": float(d.median()),
        "n_delta_pos": int((d > 0).sum()),
        "pct_delta_pos": float((d > 0).mean() * 100),
        "spearman_rho_full_vs_rho_add": float(spearmanr(g["rho_full"], g["rho_add"])[0]),
        "median_abs_delta_rho": float(d.abs().median()),
        "pct_rho_full_negative": float((g["rho_full"] < 0).mean() * 100),
        "n_delta_zero_exact": int((d == 0).sum()),
    }


# --------------------------------------------------------------------------- section 1
def recompute_gene_rhos(per300: pd.DataFrame, expr: pd.DataFrame, keymap: dict) -> pd.DataFrame:
    rows = []
    for (model, gene), g in per300.groupby(["model", "gene_id"], sort=False):
        key = keymap.get(gene)
        g = g.set_index("sample_id")
        common = g.index.intersection(expr.index)
        obs = expr.loc[common, key].to_numpy(dtype=float)
        pf = g.loc[common, "P_full"].to_numpy(dtype=float)
        pa = g.loc[common, "P_add"].to_numpy(dtype=float)
        ok = np.isfinite(obs) & np.isfinite(pf) & np.isfinite(pa)
        rows.append({
            "model": model, "gene_id": gene, "n_used": int(ok.sum()),
            "rho_full": spearmanr(pf[ok], obs[ok])[0], "rho_add": spearmanr(pa[ok], obs[ok])[0],
            "corr_full_add_spearman": spearmanr(g["P_full"], g["P_add"])[0],
            "corr_full_add_pearson": pearsonr(g["P_full"], g["P_add"])[0] if g["P_add"].nunique() > 1 and g["P_full"].nunique() > 1 else np.nan,
            "n_unique_P_full": int(g["P_full"].nunique()), "n_unique_P_add": int(g["P_add"].nunique()),
        })
    out = pd.DataFrame(rows)
    out["delta_rho"] = out["rho_full"] - out["rho_add"]
    return out


def remerge_raw(genes: set[str]) -> pd.DataFrame:
    parts = []
    for model, dirs in RAW_DIRS.items():
        for d in dirs:
            for f in sorted((SG / d).glob(f"{model}_shard*.per_individual.tsv.gz")):
                x = pd.read_csv(f, sep="\t")
                x = x[x["gene_id"].isin(genes)]
                if len(x):
                    x.insert(0, "model", model)
                    x["_file"] = f"{d}/{f.name}"
                    parts.append(x)
    return pd.concat(parts, ignore_index=True)


def section1(genes300, summary, per_ind, expr, keymap):
    S = "1 reproduce F1"
    gset = set(genes300["gene_id"])
    check(S, "300-gene set file", len(gset) == 300 and genes300["burden_quartile"].value_counts().eq(75).all(),
          f"{len(gset)} unique genes; per quartile {genes300['burden_quartile'].value_counts().sort_index().tolist()}")

    stored = summary[summary["gene_id"].isin(gset)].copy()
    dup = stored.duplicated(["model", "gene_id"]).sum()
    check(S, "stored summary: one row per model x gene", dup == 0 and stored.groupby("model")["gene_id"].nunique().eq(300).all(),
          f"duplicates={dup}; genes/model={stored.groupby('model')['gene_id'].nunique().to_dict()}")
    check(S, "300 genes are all confirmatory_400", stored["set"].eq("confirmatory_400").all(),
          f"set labels: {stored['set'].value_counts().to_dict()}")

    per300 = per_ind[per_ind["gene_id"].isin(gset)].copy()
    rec = recompute_gene_rhos(per300, expr, keymap)
    rec.to_csv(RES / "per_gene_recomputed_rho.csv", index=False)

    m = stored.merge(rec, on=["model", "gene_id"], suffixes=("_stored", "_recomp"))
    for col in ["rho_full", "rho_add", "delta_rho"]:
        mx = float((m[f"{col}_stored"] - m[f"{col}_recomp"]).abs().max())
        check(S, f"recomputed {col} == stored", mx < 1e-12, f"max |diff| = {mx:.2e} over {len(m)} model x gene rows")
    mx = float((m["corr_full_add"] - m["corr_full_add_spearman"]).abs().max())
    check(S, "recomputed within-gene corr(full, add) == stored", mx < 1e-12, f"max |diff| = {mx:.2e}")

    rows = []
    for model in MODELS:
        for source, df in [("stored_summary (paper path)", stored), ("recomputed_from_per_individual", rec)]:
            met = f1_metrics(df[df["model"] == model])
            row = {"model": LABEL[model], "source": source, "n_individuals": 421, **met}
            for k, v in PAPER_F1[model].items():
                row[f"paper_{k}"] = v
            rows.append(row)
    f1 = pd.DataFrame(rows)
    # Compare at the paper's printed precision.
    for k, nd in [("median_rho_full", 3), ("median_rho_add", 3), ("median_delta_rho", 3),
                  ("pct_delta_pos", 1), ("spearman_rho_full_vs_rho_add", 3)]:
        f1[f"match_{k}"] = (f1[k].round(nd) + 0.0) == (f1[f"paper_{k}"] + 0.0)
    f1["match_n_delta_pos"] = f1["n_delta_pos"] == f1["paper_n_delta_pos"]
    f1.to_csv(OUT / "reproduced_table_f1.csv", index=False)
    mcols = [c for c in f1.columns if c.startswith("match_")]
    bad = f1.loc[~f1[mcols].all(axis=1), ["model", "source"] + [c for c in mcols if not f1[c].all()]]
    check(S, "Table F1 reproduces at printed precision", bad.empty,
          "all 5 models x 6 columns match" if bad.empty else f"mismatches:\n{bad.to_string()}")

    # Raw shards -> merged table.
    raw = remerge_raw(gset)
    dup_raw = raw.duplicated(["model", "gene_id", "sample_id"]).sum()
    check(S, "raw shards: no duplicate model x gene x sample rows", dup_raw == 0, f"duplicates={dup_raw}; rows={len(raw)}")
    j = per300.merge(raw, on=["model", "gene_id", "sample_id"], suffixes=("", "_raw"), how="outer", indicator=True)
    only = j["_merge"].value_counts().to_dict()
    diffs = {c: float((j[c] - j[f"{c}_raw"]).abs().max()) for c in ["P_ref", "P_full", "P_add", "R"]}
    # Tolerance: values pass through a text (TSV) round trip; ~1e-13 is float formatting, not a data difference.
    check(S, "raw shards == merged per-individual table", only.get("left_only", 0) == 0 and only.get("right_only", 0) == 0
          and max(diffs.values()) < 1e-9, f"join={only}; max |diff| {diffs} (text round-trip precision)")
    return per300, rec, stored


# --------------------------------------------------------------------------- section 2a
def section2a(per300: pd.DataFrame, rec: pd.DataFrame) -> pd.DataFrame:
    S = "2a additive identities (stored, 300 genes)"
    p = per300.copy()
    p["max_hap_n"] = p[["n_variants_hap0", "n_variants_hap1"]].max(axis=1)
    p["tot_n"] = p["n_variants_hap0"] + p["n_variants_hap1"]
    out_rows = []
    for model in MODELS:
        x = p[p["model"] == model]
        has_haps = x["hap0_pred"].notna().all()
        r_err = float((x["R"] - (x["P_full"] - x["P_add"])).abs().max())
        check(S, f"{model}: R == P_full - P_add", r_err < 1e-9, f"max |err| = {r_err:.2e}")
        pref_const = x.groupby("gene_id")["P_ref"].nunique().max()
        check(S, f"{model}: one P_ref per gene", pref_const == 1, f"max distinct P_ref per gene = {pref_const}")
        if model == "nt":
            check(S, "nt: P_ref == 0 (log-likelihood-ratio convention)", bool((x["P_ref"] == 0).all()), f"{(x['P_ref'] != 0).sum()} nonzero")
            note(S, "nt: per-haplotype predictions", "not stored by run_pilot_nt.py; P_full = mean of haplotypes checked via the <=1-variant identity only")
        else:
            check(S, f"{model}: haplotype predictions stored", bool(has_haps), f"{x['hap0_pred'].isna().sum()} missing")
            e = float((x["P_full"] - 0.5 * (x["hap0_pred"] + x["hap1_pred"])).abs().max())
            rel = e / float(x["P_full"].abs().max())
            check(S, f"{model}: P_full == mean(hap0, hap1)", rel < 1e-6, f"max |err| = {e:.2e} (relative {rel:.1e})")
        z = x[x["tot_n"] == 0]
        if len(z):
            e = float(np.nanmax(np.abs(np.r_[z["P_full"] - z["P_ref"], z["P_add"] - z["P_ref"]])))
            check(S, f"{model}: no-variant individuals have P_full == P_add == P_ref", e < 1e-9,
                  f"{len(z)} gene x individual rows; max |err| = {e:.2e}")
        else:
            note(S, f"{model}: no-variant individuals", "none in the 300 genes")
        # Each haplotype carries <= 1 variant -> no interaction possible -> full must equal additive.
        s = x[(x["max_hap_n"] <= 1) & (x["tot_n"] >= 1)]
        sd = x.groupby("gene_id")["P_full"].std().reindex(s["gene_id"]).to_numpy()
        absR = s["R"].abs().to_numpy()
        n_exact = int((absR == 0).sum())
        rel = absR / np.where(sd > 0, sd, np.nan)
        detail = (f"{len(s)} rows; exact {n_exact}; max |R| = {absR.max() if len(s) else 0:.2e}; "
                  f"max |R| / SD_gene(P_full) = {np.nanmax(rel) if len(s) else 0:.2e}")
        if model == "evo2":
            # Evo2 was scored in batches of 4; a partial final batch (size 2-3) is not bit-identical to
            # batch 4 (bs=2 vs bs=1 max diff 1.5e-5).
            # The same sequence scored through the isolated and the full path can therefore differ slightly.
            # This is a numerical noise floor, not a bookkeeping error: quantify it against Evo2's signal.
            noisy = absR[absR > 0]
            multi = x[x[["n_variants_hap0", "n_variants_hap1"]].max(axis=1) >= 2]
            gene_sd = x.groupby("gene_id")["P_full"].std()
            gene_absR = multi.groupby("gene_id")["R"].apply(lambda r: r.abs().median())
            floor = float(noisy.max()) if len(noisy) else 0.0
            check(S, "evo2: <=1 variant per haplotype -> P_full == P_add up to batch-composition noise",
                  n_exact / max(len(s), 1) > 0.99 and floor < 1e-4,
                  detail + f"; non-identical rows {len(noisy)} (|R| median {np.median(noisy) if len(noisy) else 0:.1e})")
            note(S, "evo2: numerical noise floor vs signal",
                 f"noise floor (max |R| where no interaction is possible) = {floor:.2e}; "
                 f"per-gene SD of P_full: median {gene_sd.median():.2e}, 5th pct {gene_sd.quantile(0.05):.2e}, "
                 f"{int((gene_sd < 10 * floor).sum())}/300 genes have SD < 10x floor; "
                 f"per-gene median |R| (rows with >=2 variants on a haplotype): median {gene_absR.median():.2e}, "
                 f"{int((gene_absR < floor).sum())}/300 genes below the floor")
        else:
            check(S, f"{model}: <=1 variant per haplotype -> P_full == P_add",
                  len(s) == 0 or float(np.nanmax(rel)) < 1e-3, detail)
        # Additive scale: slope of (P_full - P_ref) on (P_add - P_ref) across individuals, per gene.
        slopes = []
        for gene, g in x.groupby("gene_id"):
            a = (g["P_add"] - g["P_ref"]).to_numpy()
            f = (g["P_full"] - g["P_ref"]).to_numpy()
            if np.var(a) > 0:
                slopes.append(np.cov(a, f, ddof=0)[0, 1] / np.var(a))
        slopes = np.asarray(slopes)
        q = np.quantile(slopes, [0.1, 0.25, 0.5, 0.75, 0.9])
        note(S, f"{model}: per-gene OLS slope of (P_full-P_ref) on (P_add-P_ref)",
             f"n={len(slopes)}; median {q[2]:.3f}; IQR [{q[1]:.3f}, {q[3]:.3f}]; 10-90% [{q[0]:.3f}, {q[4]:.3f}] "
             "(a wrong dosage factor of 1 or 1/4 would put the median near 0.5 or 2)")
        out_rows.append({"model": model, "median_slope_full_on_add": q[2], "slope_q25": q[1], "slope_q75": q[3]})
    return pd.DataFrame(out_rows)


# --------------------------------------------------------------------------- section 2b
def window(tss: int, width: int) -> tuple[int, int]:
    start = tss - 1 - width // 2
    return start, start + width


def section2b(genes300: pd.DataFrame, per300: pd.DataFrame, samples: list[str]) -> None:
    S = "2b VCF/hg19 re-derivation (sample genes)"
    fasta = pysam.FastaFile(str(SG / "reference/hg19.fa"))
    lens = {c: fasta.get_reference_length(c) for c in HG19_LEN if c in fasta.references}
    bad = {c: (lens.get(c), L) for c, L in HG19_LEN.items() if lens.get(c) != L}
    check(S, "reference FASTA is UCSC hg19", not bad, f"22 autosome lengths match hg19" if not bad else f"mismatch {bad}")

    # Gene coordinates must be Huang et al.'s hg19 gene list.
    huang = pd.read_csv(SG / "source_repo/data/gene_list.csv", header=None,
                        names=["gene_id", "chrom", "tss", "symbol", "strand"], dtype={"chrom": str})
    m = genes300.merge(huang, on="gene_id", how="left")
    ok = (m["chromosome"] == "chr" + m["chrom"]) & (m["TSS"] == m["tss"])
    check(S, "300 gene TSSs == Huang gene_list.csv (hg19)", bool(ok.all()), f"{int(ok.sum())}/300 match")

    sample_genes = (genes300.sort_values(["burden_quartile", "selection_hash"])
                    .groupby("burden_quartile").head(N_SAMPLE_GENES_PER_QUARTILE))
    note(S, "sample genes", ", ".join(f"{g} (Q{q}, {n} common SNVs)" for g, q, n in
                                      zip(sample_genes["gene_id"], sample_genes["burden_quartile"], sample_genes["n_common_snvs_maf_ge_0.05"])))
    rows = []
    vcf_samples_checked = False
    for _, gene in sample_genes.iterrows():
        chrom, tss, gid = gene["chromosome"], int(gene["TSS"]), gene["gene_id"]
        vcf_path = next((SG / "genotypes/indexed").glob(f"GEUVADIS.{chrom}.*.genotypes.vcf.gz"))
        vcf = pysam.VariantFile(str(vcf_path))
        header_samples = list(vcf.header.samples)
        if not vcf_samples_checked:
            check(S, "VCF samples == the 421 benchmark samples", set(header_samples) == set(samples) and len(header_samples) == 421,
                  f"VCF has {len(header_samples)} samples; same order as samples.txt: {header_samples == samples}")
            contigs = list(vcf.header.contigs)
            note(S, "VCF chromosome naming", f"contigs in header: {contigs[:3]}... (n={len(contigs)}); "
                 f"reference line: {[r.value for r in vcf.header.records if r.key == 'reference'][:1]}")
            vcf_samples_checked = True
        col = {s: i for i, s in enumerate(header_samples)}
        order = np.array([col[s] for s in samples])
        big_start, big_end = window(tss, max(WIDTH.values()))
        cnum = chrom.removeprefix("chr")
        recs = []  # (pos, ref, alt, gt matrix (421, 2) int8 with -1 = missing)
        n_multi = n_indel = n_ref_mismatch = n_missing_gt = n_unphased_het = 0
        for rec in vcf.fetch(cnum, max(big_start, 0), big_end):
            fields = str(rec).rstrip("\n").split("\t")
            ref, alts = fields[3], fields[4].split(",")
            if len(alts) != 1:
                n_multi += 1
                continue
            if len(ref) != 1 or len(alts[0]) != 1:
                n_indel += 1
                continue
            pos = int(fields[1])
            if fasta.fetch(chrom, pos - 1, pos).upper() != ref.upper():
                n_ref_mismatch += 1
            fmt = fields[8].split(":")
            gi = fmt.index("GT")
            gts = np.full((len(header_samples), 2), -1, dtype=np.int8)
            for k, sf in enumerate(fields[9:]):
                gt = sf.split(":")[gi]
                if "|" in gt:
                    a, b = gt.split("|")
                elif "/" in gt:
                    a, b = gt.split("/")
                    if a != b and a != "." and b != ".":
                        n_unphased_het += 1
                else:
                    a = b = gt
                if a == "." or b == ".":
                    n_missing_gt += 1
                    continue
                gts[k] = (int(a), int(b))
            recs.append((pos, ref.upper(), alts[0].upper(), gts[order]))
        for model in MODELS:
            ws, we = window(tss, WIDTH[model])
            sel = [r for r in recs if ws <= r[0] - 1 < we and (r[3] == 1).any()]
            H = np.stack([r[3] for r in sel], axis=2) if sel else np.zeros((421, 2, 0), np.int8)  # (421, 2, V)
            H = np.where(H < 0, 0, H)  # pilot treats missing as reference; count reported separately
            n0, n1 = H[:, 0, :].sum(axis=1), H[:, 1, :].sum(axis=1)
            x = per300[(per300["model"] == model) & (per300["gene_id"] == gid)].set_index("sample_id").loc[samples]
            match0 = (x["n_variants_hap0"].to_numpy() == n0)
            match1 = (x["n_variants_hap1"].to_numpy() == n1)
            D = H.sum(axis=1).astype(float)  # dosage (421, V)
            y_add = 2.0 * (x["P_add"] - x["P_ref"]).to_numpy()
            # Isolated effects observed through the FULL path: individuals with exactly one ALT copy in total.
            one = np.where(D.sum(axis=1) == 1)[0]
            delta_full: dict[int, list[float]] = {}
            for i in one:
                v = int(np.where(D[i] == 1)[0][0])
                delta_full.setdefault(v, []).append(2.0 * (x["P_full"].iloc[i] - x["P_ref"].iloc[i]))
            if model != "nt":  # stored haplotype predictions: haplotypes carrying exactly one variant
                for i in range(421):
                    for c, hcol in [(0, "hap0_pred"), (1, "hap1_pred")]:
                        vs = np.where(H[i, c] == 1)[0]
                        if len(vs) == 1:
                            delta_full.setdefault(int(vs[0]), []).append(x[hcol].iloc[i] - x["P_ref"].iloc[i])
            known = {v: float(np.mean(d)) for v, d in delta_full.items()}
            spread = max((np.ptp(d) for d in delta_full.values()), default=0.0)
            testable = [i for i in range(421) if D[i].sum() > 0 and set(np.where(D[i] > 0)[0]) <= set(known)]
            dv = np.array([known.get(v, np.nan) for v in range(D.shape[1])])
            res_half = res_one = np.array([0.0])
            if testable:
                pred_half = 0.5 * np.nansum(D[testable] * dv, axis=1)
                obs = (x["P_add"] - x["P_ref"]).to_numpy()[testable]
                res_half = obs - pred_half
                res_one = obs - 2 * pred_half
            # Least squares: 2 (P_add - P_ref) = D delta.
            rank = int(np.linalg.matrix_rank(D)) if D.shape[1] else 0
            ls_resid = ls_vs_known = np.nan
            if D.shape[1]:
                sol, *_ = np.linalg.lstsq(D, y_add, rcond=None)
                ls_resid = float(np.linalg.norm(D @ sol - y_add) / max(np.linalg.norm(y_add), 1e-30))
                if rank == D.shape[1] and known:
                    kv = np.array(sorted(known))
                    ls_vs_known = float(np.max(np.abs(sol[kv] - dv[kv])))
            gscale = float(x["P_full"].std())
            rows.append({
                "gene_id": gid, "model": model, "window_bp": WIDTH[model], "n_snv_variants_with_carrier": len(sel),
                "hap_count_match_hap0": int(match0.sum()), "hap_count_match_hap1": int(match1.sum()),
                "n_multiallelic_skipped_in_largest_window": n_multi, "n_indel_skipped_in_largest_window": n_indel,
                "n_ref_mismatch_vs_hg19": n_ref_mismatch, "n_missing_gt_calls": n_missing_gt, "n_unphased_het_calls": n_unphased_het,
                "n_variants_with_known_isolated_effect": len(known), "max_spread_repeated_isolated_effect": spread,
                "n_individuals_testable": len(testable),
                "max_abs_resid_dosage_half": float(np.max(np.abs(res_half))),
                "max_abs_resid_if_dosage_one": float(np.max(np.abs(res_one))),
                "sd_gene_P_full": gscale, "rank_dosage_matrix": rank,
                "lstsq_relative_residual": ls_resid, "lstsq_full_column_rank": rank == D.shape[1],
                "lstsq_delta_vs_full_path_delta_max_abs": ls_vs_known,
            })
    r = pd.DataFrame(rows)
    r.to_csv(RES / "construction_check_sample_genes.csv", index=False)
    check(S, "per-sample haplotype variant counts re-derived from VCF == stored",
          bool((r["hap_count_match_hap0"] == 421).all() and (r["hap_count_match_hap1"] == 421).all()),
          f"{len(r)} gene x model combinations; min matching samples hap0={r['hap_count_match_hap0'].min()}, hap1={r['hap_count_match_hap1'].min()}")
    check(S, "VCF REF alleles == hg19", int(r["n_ref_mismatch_vs_hg19"].sum()) == 0,
          f"{int(r.drop_duplicates('gene_id')['n_ref_mismatch_vs_hg19'].sum())} mismatches")
    check(S, "phased, non-missing genotypes", int(r["n_missing_gt_calls"].sum()) == 0 and int(r["n_unphased_het_calls"].sum()) == 0,
          f"missing calls={int(r.drop_duplicates('gene_id')['n_missing_gt_calls'].sum())}; unphased hets={int(r.drop_duplicates('gene_id')['n_unphased_het_calls'].sum())}")
    note(S, "skipped records (largest window, all sample genes)",
         f"multiallelic={int(r.drop_duplicates('gene_id')['n_multiallelic_skipped_in_largest_window'].sum())}, "
         f"indels={int(r.drop_duplicates('gene_id')['n_indel_skipped_in_largest_window'].sum())} (SNV-only by design, as Huang et al.)")
    t = r[r["n_individuals_testable"] > 0]
    rel_half = (t["max_abs_resid_dosage_half"] / t["sd_gene_P_full"]).max() if len(t) else np.nan
    rel_one = (t["max_abs_resid_if_dosage_one"] / t["sd_gene_P_full"]).min() if len(t) else np.nan
    check(S, "additive = P_ref + 1/2 sum dosage x isolated effect (effects taken from the full path)",
          len(t) > 0 and rel_half < 1e-3,
          f"{len(t)} gene x model combos, {int(t['n_individuals_testable'].sum())} testable individuals; "
          f"max |resid|/SD = {rel_half:.2e} with factor 1/2 vs min {rel_one:.2e} if the factor were 1")
    l = r[r["lstsq_full_column_rank"] & r["lstsq_delta_vs_full_path_delta_max_abs"].notna()]
    note(S, "least-squares recovery of isolated effects from P_add",
         f"max relative residual {r['lstsq_relative_residual'].max():.2e} (all combos); "
         f"identifiable combos={len(l)}, max |LS delta - full-path delta| = {l['lstsq_delta_vs_full_path_delta_max_abs'].max() if len(l) else float('nan'):.2e}")


# --------------------------------------------------------------------------- section 2c
def section2c(per_ind: pd.DataFrame, genes300: pd.DataFrame, keymap: dict) -> None:
    S = "2c Enformer vs Huang et al. released predictions"
    huang = pd.read_csv(SG / "predictions_original/enformer_sample_preds.csv", index_col=0)
    huang_ref = pd.read_csv(SG / "predictions_original/all_models_ref_preds.csv", index_col=0)["Enformer"]
    x = per_ind[(per_ind["model"] == "enformer") & per_ind["gene_id"].isin(set(genes300["gene_id"]))]
    rows = []
    for gene, g in x.groupby("gene_id"):
        k = keymap[gene]
        if k not in huang.columns:
            continue
        g = g.set_index("sample_id")
        common = g.index.intersection(huang.index)
        a, b = g.loc[common, "P_full"].to_numpy(), huang.loc[common, k].to_numpy()
        rows.append({"gene_id": gene, "n": len(common), "pearson": pearsonr(a, b)[0] if np.std(a) > 0 and np.std(b) > 0 else np.nan,
                     "spearman": spearmanr(a, b)[0], "median_abs_diff": float(np.median(np.abs(a - b))),
                     "sd_ours": float(np.std(a)), "ref_ours": float(g["P_ref"].iloc[0]),
                     "ref_huang": float(huang_ref.get(k, np.nan))})
    r = pd.DataFrame(rows)
    r.to_csv(RES / "enformer_vs_huang_released.csv", index=False)
    q = r["spearman"].quantile([0.0, 0.05, 0.5]).to_numpy()
    check(S, "our Enformer P_full tracks Huang's released personal predictions",
          len(r) == 300 and q[2] > 0.99,
          f"{len(r)}/300 genes comparable; across-individual Spearman median {q[2]:.4f}, 5th pct {q[1]:.4f}, min {q[0]:.4f}; "
          f"Pearson median {r['pearson'].median():.4f}; median |diff| {r['median_abs_diff'].median():.3g}")
    note(S, "reference prediction parity", f"Pearson(P_ref ours, Huang ref) over genes = {pearsonr(r['ref_ours'], r['ref_huang'])[0]:.4f}; "
         f"median |diff| {np.median(np.abs(r['ref_ours'] - r['ref_huang'])):.3g}")
    worst = r.nsmallest(5, "spearman")[["gene_id", "spearman", "pearson", "sd_ours"]]
    note(S, "lowest-parity genes", worst.to_string(index=False).replace("\n", " ; "))


# --------------------------------------------------------------------------- section 3
def section3(summary, per_ind, per300, rec, expr, samples, genes300, keymap):
    S = "3 evaluation consistency"
    check(S, "samples.txt: 421 unique IDs", len(samples) == 421 and len(set(samples)) == 421, f"{len(samples)} IDs")
    check(S, "expression rows == the 421 samples", set(expr.index) == set(samples) and expr.index.is_unique,
          f"expression has {expr.shape[0]} samples x {expr.shape[1]} genes; same order: {list(expr.index) == samples}")
    lower_dupes = expr.columns.str.lower().duplicated().sum()
    keys = [keymap.get(g) for g in genes300["gene_id"]]
    check(S, "300 genes map to a unique expression column", all(k in expr.columns for k in keys) and lower_dupes == 0 and len(set(keys)) == 300,
          f"{sum(k in expr.columns for k in keys)}/300 found; duplicated lower-case columns in matrix={lower_dupes}")
    ex = expr[keys]
    check(S, "no missing expression for the 300 genes", int(ex.isna().sum().sum()) == 0, f"{int(ex.isna().sum().sum())} NaN")
    for model in MODELS:
        x = per300[per300["model"] == model]
        ss = x.groupby("gene_id")["sample_id"].apply(lambda s: set(s) == set(samples) and len(s) == 421)
        nan = int(x[["P_full", "P_add", "P_ref"]].isna().sum().sum()) + int((~np.isfinite(x[["P_full", "P_add"]])).sum().sum())
        check(S, f"{model}: 300 genes x exactly the 421 samples, finite full & additive", len(ss) == 300 and bool(ss.all()) and nan == 0,
              f"genes={len(ss)}; genes with exact sample set={int(ss.sum())}; non-finite={nan}")
    rr = rec
    check(S, "all 300 x 5 correlations use 421 individuals", bool((rr["n_used"] == 421).all()), f"min n_used = {rr['n_used'].min()}")
    const = rr[(rr["n_unique_P_full"] <= 1) | (rr["n_unique_P_add"] <= 1)]
    check(S, "no constant predictions among the 300 genes", const.empty, f"{len(const)} constant model x gene")
    few = rr.groupby("model")["n_unique_P_add"].agg(lambda s: int((s < 10).sum()))
    note(S, "genes with <10 distinct additive predictions (heavy ties)", few.to_dict().__repr__())
    d = (rr["delta_rho"] - (rr["rho_full"] - rr["rho_add"])).abs().max()
    check(S, "Delta rho = rho_full - rho_add", d < 1e-15, f"max |err| = {d:.1e}")

    # How the 300 were chosen: the 389 confirmatory genes evaluable by every model.
    conf = summary[summary["set"] == "confirmatory_400"]
    ev = conf.dropna(subset=["rho_full", "rho_add"]).groupby("gene_id")["model"].nunique()
    excluded = sorted(set(conf["gene_id"]) - set(ev[ev == 5].index))
    reasons = []
    for g in excluded:
        sub = conf[conf["gene_id"] == g]
        nan_models = sub.loc[sub["rho_full"].isna() | sub["rho_add"].isna(), "model"].tolist()
        missing_models = sorted(set(MODELS) - set(sub["model"]))
        key = keymap.get(g)
        why = []
        if key is None or key not in expr.columns:
            why.append("no expression column (symbol)")
        else:
            pi = per_ind[(per_ind["gene_id"] == g)]
            for mdl in nan_models:
                y = pi[pi["model"] == mdl]
                if y["P_full"].nunique() <= 1 or y["P_add"].nunique() <= 1:
                    why.append(f"{mdl}: constant prediction (n_variants={int(sub.loc[sub['model'] == mdl, 'n_variants'].iloc[0])})")
                else:
                    why.append(f"{mdl}: NaN rho")
        if missing_models:
            why.append(f"not run for {missing_models}")
        reasons.append({"gene_id": g, "gene_symbol": sub["gene_symbol"].iloc[0], "models_nan": ",".join(map(str, nan_models)), "reason": "; ".join(why)})
    pd.DataFrame(reasons).to_csv(RES / "confirmatory_genes_not_eligible.csv", index=False)
    check(S, "389 = confirmatory genes evaluable in all five models", int((ev == 5).sum()) == 389,
          f"{int((ev == 5).sum())} eligible; {len(excluded)} excluded -> results/confirmatory_genes_not_eligible.csv")
    note(S, "exclusion reasons", "; ".join(f"{r['gene_id']}: {r['reason']}" for r in reasons))


# --------------------------------------------------------------------------- section 4
def section4(per300: pd.DataFrame, rec: pd.DataFrame) -> None:
    rows = []
    per_gene_rows = []
    for model in MODELS:
        x = per300[per300["model"] == model].copy()
        sd = x.groupby("gene_id")["P_full"].transform("std")
        x["R_scaled"] = x["R"] / sd
        multi = (x[["n_variants_hap0", "n_variants_hap1"]].max(axis=1) >= 2)
        g = rec[rec["model"] == model]
        gstats = x.groupby("gene_id").agg(var_R=("R", "var"), var_full=("P_full", "var"), var_add=("P_add", "var"),
                                          mean_R=("R", "mean"), mean_abs_R=("R", lambda s: s.abs().mean()))
        gstats["var_R_over_var_full"] = gstats["var_R"] / gstats["var_full"]
        gstats = gstats.join(g.set_index("gene_id")[["corr_full_add_spearman", "corr_full_add_pearson", "rho_full", "rho_add", "delta_rho"]])
        gstats.insert(0, "model", LABEL[model])
        per_gene_rows.append(gstats.reset_index())
        absR = x["R"].abs()
        q = x["R"].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_numpy()
        qs = x["R_scaled"].abs().quantile([0.5, 0.9, 0.99]).to_numpy()
        cs = g["corr_full_add_spearman"]
        cp = g["corr_full_add_pearson"]
        rows.append({
            "model": LABEL[model], "n_genes": g["gene_id"].nunique(), "n_gene_individual_rows": len(x),
            "within_gene_spearman_full_add_median": cs.median(), "within_gene_spearman_q05": cs.quantile(0.05),
            "within_gene_spearman_q25": cs.quantile(0.25), "within_gene_spearman_min": cs.min(),
            "within_gene_pearson_full_add_median": cp.median(), "within_gene_pearson_q05": cp.quantile(0.05),
            "pct_genes_spearman_ge_0.99": (cs >= 0.99).mean() * 100, "pct_genes_spearman_lt_0.9": (cs < 0.9).mean() * 100,
            "R_q01": q[0], "R_q05": q[1], "R_q25": q[2], "R_median": q[3], "R_q75": q[4], "R_q95": q[5], "R_q99": q[6],
            "mean_R": x["R"].mean(), "median_abs_R": absR.median(),
            "median_abs_R_over_gene_sd_full": qs[0], "q90_abs_R_over_gene_sd_full": qs[1], "q99_abs_R_over_gene_sd_full": qs[2],
            "median_gene_var_R_over_var_full": gstats["var_R_over_var_full"].median(),
            "median_gene_mean_R_over_sd_full": (gstats["mean_R"] / np.sqrt(gstats["var_full"])).median(),
            "median_gene_abs_mean_R_over_sd_full": (gstats["mean_R"].abs() / np.sqrt(gstats["var_full"])).median(),
            "median_gene_sd_R_over_sd_full": np.sqrt(gstats["var_R_over_var_full"]).median(),
            "pct_rows_identical_exact": (x["P_full"] == x["P_add"]).mean() * 100,
            "pct_rows_abs_R_lt_1e-6": (absR < 1e-6).mean() * 100,
            "pct_rows_abs_R_lt_1pct_gene_sd": (x["R_scaled"].abs() < 0.01).mean() * 100,
            "pct_rows_any_haplotype_ge2_variants": multi.mean() * 100,
            "pct_identical_exact_among_ge2_variant_rows": (x.loc[multi, "P_full"] == x.loc[multi, "P_add"]).mean() * 100,
            "pct_genes_all_rows_identical": (x.assign(_eq=x["P_full"] == x["P_add"]).groupby("gene_id")["_eq"].all()).mean() * 100,
            "median_variants_per_haplotype": x[["n_variants_hap0", "n_variants_hap1"]].stack().median(),
        })
    pd.DataFrame(rows).to_csv(OUT / "full_vs_additive_summary.csv", index=False)
    pd.concat(per_gene_rows, ignore_index=True).to_csv(RES / "per_gene_full_vs_additive.csv", index=False)
    print(pd.DataFrame(rows).T.to_string(), flush=True)


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    genes300, summary, per_ind, expr, genes_all, samples = load_inputs()
    keymap = expr_key_map(genes_all)
    per300, rec, stored = section1(genes300, summary, per_ind, expr, keymap)
    slopes = section2a(per300, rec)
    slopes.to_csv(RES / "additive_scale_slopes.csv", index=False)
    section2b(genes300, per300, samples)
    section2c(per_ind, genes300, keymap)
    section3(summary, per_ind, per300, rec, expr, samples, genes300, keymap)
    section4(per300, rec)
    pd.DataFrame(CHECKS).to_csv(RES / "qc_checks.tsv", sep="\t", index=False)
    n_fail = sum(c["status"] == "FAIL" for c in CHECKS)
    print(f"\nDONE: {len(CHECKS)} checks, {n_fail} FAIL", flush=True)
    (RES / "qc_status.json").write_text(json.dumps({"n_checks": len(CHECKS), "n_fail": n_fail}, indent=2))


if __name__ == "__main__":
    main()
