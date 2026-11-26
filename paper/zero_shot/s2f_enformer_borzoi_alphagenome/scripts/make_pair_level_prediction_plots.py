#!/usr/bin/env python3
"""Create final pair-level MPRA prediction benchmark plots and share package."""

from __future__ import annotations

import os
import argparse
import re
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_DIR = Path(os.environ.get("PROJECT_ROOT", "."))

MODEL_DIRS = {
    "enformer": {
        "label": "Enformer",
        "abell": PROJECT_DIR / "abell_pair_haplotype_predictions/model_full/enformer/full_pair_haplotype_predictions.long.tsv.gz",
        "siraj": PROJECT_DIR / "siraj_pair_haplotype_predictions/model_full/enformer/full_pair_haplotype_predictions.long.tsv.gz",
    },
    "borzoi": {
        "label": "Borzoi",
        "abell": PROJECT_DIR / "abell_pair_haplotype_predictions/model_full/borzoi/full_pair_haplotype_predictions.long.tsv.gz",
        "siraj": PROJECT_DIR / "siraj_pair_haplotype_predictions/model_full/borzoi/full_pair_haplotype_predictions.long.tsv.gz",
    },
    "alphagenome_pt": {
        "label": "AlphaGenome 16kb",
        "abell": PROJECT_DIR
        / "abell_pair_haplotype_predictions/model_full/alphagenome_pt/full_pair_haplotype_predictions.long.tsv.gz",
        "siraj": PROJECT_DIR
        / "siraj_pair_haplotype_predictions/model_full/alphagenome_pt/full_pair_haplotype_predictions.long.tsv.gz",
    },
}

ABELL_PAIR = PROJECT_DIR / "share/abell_mpra_hg38_full/abell_pair_level_table.hg38.tsv"
SIRAJ_PAIR = PROJECT_DIR / "share/siraj_mpra_hg38_full/siraj_pair_level_table.hg38.tsv"
SIRAJ_AUDIT = PROJECT_DIR / "siraj_epsilon_audit/siraj_pair_level_table.with_official_haplos_ints.tsv"
DEFAULT_GTF = Path(os.environ.get("REF_DIR", ".")) / "gencode.v46lift37.basic.annotation.gtf"

MODEL_TRACK_SETS = {
    "enformer": [
        ("DNase", {"DNase"}, "#9ad08f", ""),
        ("DNase+H3K", {"DNase", "H3K"}, "#38a854", ""),
        ("CAGE", {"CAGE"}, "#0b7d3b", ""),
        ("DNase+H3K+CAGE", {"DNase", "H3K", "CAGE"}, "#075c37", ""),
    ],
    "alphagenome_pt": [
        ("DNase", {"DNase"}, "#d8b4fe", ""),
        ("DNase+H3K", {"DNase", "H3K"}, "#a855f7", ""),
        ("CAGE", {"CAGE"}, "#7e22ce", ""),
        ("DNase+H3K+CAGE", {"DNase", "H3K", "CAGE"}, "#581c87", ""),
    ],
    "borzoi": [
        ("DNase", {"DNase"}, "#87ceeb", "//"),
        ("DNase+H3K", {"DNase", "H3K"}, "#6aa4d9", "//"),
        ("RNA", {"RNA"}, "#9b1d20", ""),
        ("DNase+H3K+RNA", {"DNase", "H3K", "RNA"}, "#4a143f", ""),
    ],
}

MODALITY_BITS = {"DNase": 1, "H3K": 2, "CAGE": 4, "RNA": 8, "Other": 16}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(PROJECT_DIR / "pair_level_predictions/plots_pair_level_final"))
    ap.add_argument("--share_dir", default=str(PROJECT_DIR / "share/pair_level_prediction_figures_minimal_share"))
    ap.add_argument("--chunksize", type=int, default=250_000)
    ap.add_argument("--gtf", default=str(DEFAULT_GTF))
    ap.add_argument("--per_gene_min_pairs", type=int, default=5)
    ap.add_argument("--per_gene_top_genes", type=int, default=30)
    return ap.parse_args()


def modality(description: object) -> str:
    text = str(description).upper()
    if text.startswith("DNASE") or "DNASE:" in text or "OUTPUT_TYPE | DNASE" in text:
        return "DNase"
    if text.startswith("CAGE") or "CAGE:" in text or "OUTPUT_TYPE | CAGE" in text:
        return "CAGE"
    if "RNA_SEQ" in text or "RNA-SEQ" in text or "RNA:" in text or "OUTPUT_TYPE | RNA" in text:
        return "RNA"
    if "H3K" in text or "CHIP_HISTONE" in text:
        return "H3K"
    return "Other"


def safe_corr(x: pd.Series, y: pd.Series, method: str) -> float:
    sub = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 3 or sub["x"].nunique() < 2 or sub["y"].nunique() < 2:
        return float("nan")
    return float(sub["x"].corr(sub["y"], method=method))


def strip_ensg(gene_id: object) -> str:
    text = str(gene_id).strip()
    if "." in text:
        text = text.split(".", 1)[0]
    return text


def split_gene_ids(value: object) -> list[str]:
    if pd.isna(value):
        return []
    genes = []
    for raw in re.split(r"[;,]", str(value)):
        gene = strip_ensg(raw)
        if not gene or gene.lower() in {"na", "nan", "none", "."} or gene == "-":
            continue
        if gene.startswith("ENSG"):
            genes.append(gene)
    return genes


def parse_gtf_attr(attrs: str, key: str) -> str | None:
    match = re.search(rf'{key} "([^"]+)"', attrs)
    return match.group(1) if match else None


def build_gene_name_map(gtf: Path, wanted: set[str]) -> pd.DataFrame:
    if not wanted:
        return pd.DataFrame(columns=["gene_id", "gene_name", "gene_type"])
    if not gtf.exists():
        return pd.DataFrame({"gene_id": sorted(wanted), "gene_name": sorted(wanted), "gene_type": ""})
    rows = []
    seen = set()
    with gtf.open() as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2] != "gene":
                continue
            gene_id_raw = parse_gtf_attr(fields[8], "gene_id")
            gene_name = parse_gtf_attr(fields[8], "gene_name")
            gene_type = parse_gtf_attr(fields[8], "gene_type") or ""
            if not gene_id_raw or not gene_name:
                continue
            gene_id = strip_ensg(gene_id_raw)
            if gene_id not in wanted or gene_id in seen:
                continue
            rows.append({"gene_id": gene_id, "gene_name": gene_name, "gene_type": gene_type})
            seen.add(gene_id)
            if len(seen) == len(wanted):
                break
    out = pd.DataFrame(rows)
    missing = sorted(wanted.difference(set(out["gene_id"]))) if not out.empty else sorted(wanted)
    if missing:
        out = pd.concat(
            [out, pd.DataFrame({"gene_id": missing, "gene_name": missing, "gene_type": ""})],
            ignore_index=True,
        )
    return out.drop_duplicates("gene_id")


def recoded_epsilon_from_lowest(df: pd.DataFrame, lowest_col: str) -> pd.Series:
    raw = df["S11"] - df["S10"] - df["S01"] + df["S00"]
    out = pd.Series(np.nan, index=df.index, dtype=float)
    lowest = df[lowest_col].astype("string").str.lower()

    rr = lowest.eq("rr")
    ar = lowest.eq("ar")
    ra = lowest.eq("ra")
    aa = lowest.eq("aa")
    out.loc[rr] = raw.loc[rr]
    out.loc[ar] = df.loc[ar, "S01"] - df.loc[ar, "S00"] - df.loc[ar, "S11"] + df.loc[ar, "S10"]
    out.loc[ra] = df.loc[ra, "S10"] - df.loc[ra, "S11"] - df.loc[ra, "S00"] + df.loc[ra, "S01"]
    out.loc[aa] = df.loc[aa, "S00"] - df.loc[aa, "S01"] - df.loc[aa, "S10"] + df.loc[aa, "S11"]
    return out


def load_pair_truths() -> tuple[pd.DataFrame, pd.DataFrame]:
    abell = pd.read_csv(ABELL_PAIR, sep="\t")
    abell = abell.reset_index(names="pair_row_index")
    abell["pair_id"] = abell["pair_row_index"].map(lambda i: f"abell_pair_{i:05d}")
    abell["abell_mpra_epsilon"] = pd.to_numeric(abell["mpra_epsilon"], errors="coerce")
    abell["observed_epsilon_from_activity"] = (
        pd.to_numeric(abell["activity_joint"], errors="coerce")
        - pd.to_numeric(abell["activity_var1"], errors="coerce")
        - pd.to_numeric(abell["activity_var2"], errors="coerce")
    )
    abell = abell[["pair_id", "pair_row_index", "cell_type", "abell_mpra_epsilon", "observed_epsilon_from_activity"]]

    if SIRAJ_AUDIT.exists():
        siraj = pd.read_csv(SIRAJ_AUDIT, sep="\t")
    else:
        siraj = pd.read_csv(SIRAJ_PAIR, sep="\t")
        siraj["epsilon_raw_activity_did"] = (
            pd.to_numeric(siraj["activity_altalt"], errors="coerce")
            - pd.to_numeric(siraj["activity_altref"], errors="coerce")
            - pd.to_numeric(siraj["activity_refalt"], errors="coerce")
            + pd.to_numeric(siraj["activity_refref"], errors="coerce")
        )
        siraj["epsilon_siraj_style_activity_recode"] = np.nan
        siraj["siraj_style_lowest_source_from_activity"] = pd.NA
        siraj["official_lowest_source"] = pd.NA
    siraj = siraj.reset_index(names="pair_row_index")
    siraj["pair_id"] = siraj["pair_row_index"].map(lambda i: f"siraj_pair_{i:05d}")
    rename = {
        "mpra_epsilon": "siraj_mpra_epsilon",
        "epsilon_raw_activity_did": "observed_epsilon_from_activity",
        "epsilon_siraj_style_activity_recode": "siraj_style_activity_recode_epsilon",
    }
    siraj = siraj.rename(columns=rename)
    siraj["cell_type"] = (
        siraj["cell_type"]
        .astype("string")
        .replace(
            {
                "A549": "A549",
                "HCT116": "HCT116",
                "HEPG2": "HepG2",
                "K562": "K562",
                "SKNSH": "SK-N-SH",
            }
        )
    )
    keep = [
        "pair_id",
        "pair_row_index",
        "cell_type",
        "siraj_mpra_epsilon",
        "observed_epsilon_from_activity",
        "siraj_style_activity_recode_epsilon",
        "siraj_style_lowest_source_from_activity",
        "official_lowest_source",
    ]
    for col in keep:
        if col not in siraj.columns:
            siraj[col] = pd.NA
    num_cols = ["siraj_mpra_epsilon", "observed_epsilon_from_activity", "siraj_style_activity_recode_epsilon"]
    for col in num_cols:
        siraj[col] = pd.to_numeric(siraj[col], errors="coerce")
    return abell, siraj[keep]


def build_pair_gene_map(gtf: Path) -> pd.DataFrame:
    rows = []
    abell = pd.read_csv(ABELL_PAIR, sep="\t")
    for idx, row in abell.reset_index(names="pair_row_index").iterrows():
        for gene in split_gene_ids(row.get("gene_id")):
            rows.append(
                {
                    "dataset": "abell",
                    "cell_type": row["cell_type"],
                    "pair_id": f"abell_pair_{idx:05d}",
                    "pair_row_index": idx,
                    "gene_id": gene,
                }
            )

    siraj = pd.read_csv(SIRAJ_PAIR, sep="\t")
    siraj["cell_type"] = (
        siraj["cell_type"]
        .astype("string")
        .replace({"A549": "A549", "HCT116": "HCT116", "HEPG2": "HepG2", "K562": "K562", "SKNSH": "SK-N-SH"})
    )
    for idx, row in siraj.reset_index(names="pair_row_index").iterrows():
        genes = set(split_gene_ids(row.get("gene1")) + split_gene_ids(row.get("gene2")))
        for gene in sorted(genes):
            rows.append(
                {
                    "dataset": "siraj",
                    "cell_type": row["cell_type"],
                    "pair_id": f"siraj_pair_{idx:05d}",
                    "pair_row_index": idx,
                    "gene_id": gene,
                }
            )

    pair_gene = pd.DataFrame(rows).drop_duplicates(["dataset", "cell_type", "pair_id", "gene_id"])
    gene_map = build_gene_name_map(gtf, set(pair_gene["gene_id"]))
    pair_gene = pair_gene.merge(gene_map, on="gene_id", how="left")
    pair_gene["gene_name"] = pair_gene["gene_name"].fillna(pair_gene["gene_id"])
    return pair_gene


def init_accumulators() -> dict[tuple[str, str, str, str], dict[str, float]]:
    return defaultdict(lambda: {"sum": 0.0, "count": 0, "bits": 0})


def update_accumulators(
    acc: dict[tuple[str, str, str, str], dict[str, float]],
    chunk: pd.DataFrame,
    model: str,
    dataset: str,
) -> None:
    if "target_description" not in chunk.columns:
        chunk["target_description"] = chunk.get("description", "")
    chunk["modality"] = chunk["target_description"].map(modality)
    chunk["modality_bit"] = chunk["modality"].map(MODALITY_BITS).fillna(MODALITY_BITS["Other"]).astype(int)

    pred_sources = [("raw_did", "predicted_epsilon")]
    if dataset == "siraj":
        if "siraj_style_lowest_source_from_activity" in chunk.columns:
            chunk["predicted_epsilon_siraj_style_recode"] = recoded_epsilon_from_lowest(
                chunk, "siraj_style_lowest_source_from_activity"
            )
            pred_sources.append(("siraj_style_activity_recode", "predicted_epsilon_siraj_style_recode"))
        if "official_lowest_source" in chunk.columns:
            chunk["predicted_epsilon_official_recode"] = recoded_epsilon_from_lowest(chunk, "official_lowest_source")
            pred_sources.append(("siraj_official_mpra_epsilon", "predicted_epsilon_official_recode"))

    group_cols = ["source_table", "cell_type", "pair_id", "pair_row_index", "modality_bit"]
    for pred_label, pred_col in pred_sources:
        if pred_col not in chunk.columns:
            continue
        pred_chunk = chunk.dropna(subset=[pred_col])
        if pred_chunk.empty:
            continue
        for track_set, allowed, _, _ in MODEL_TRACK_SETS[model]:
            allowed_bits = {MODALITY_BITS[m] for m in allowed}
            sub = pred_chunk[pred_chunk["modality_bit"].isin(allowed_bits)]
            if sub.empty:
                continue
            grouped = (
                sub.groupby(group_cols, dropna=False)[pred_col]
                .agg(["sum", "count"])
                .reset_index()
            )
            for row in grouped.itertuples(index=False):
                key = (str(row.cell_type), str(row.pair_id), track_set, pred_label)
                acc_row = acc[key]
                acc_row["sum"] += float(row.sum)
                acc_row["count"] += int(row.count)
                acc_row["bits"] = int(acc_row["bits"]) | int(row.modality_bit)


def summarize_model_dataset(model: str, dataset: str, truth: pd.DataFrame, chunksize: int) -> pd.DataFrame:
    path = MODEL_DIRS[model][dataset]
    usecols = [
        "source_table",
        "cell_type",
        "pair_id",
        "pair_row_index",
        "target_description",
        "predicted_epsilon",
        "S00",
        "S10",
        "S01",
        "S11",
    ]
    truth_cols = ["pair_id", "pair_row_index", "cell_type"]
    if dataset == "abell":
        truth_cols += ["abell_mpra_epsilon", "observed_epsilon_from_activity"]
    else:
        truth_cols += [
            "siraj_mpra_epsilon",
            "observed_epsilon_from_activity",
            "siraj_style_activity_recode_epsilon",
            "siraj_style_lowest_source_from_activity",
            "official_lowest_source",
        ]
    truth_sub = truth[truth_cols].copy()

    acc = init_accumulators()
    reader = pd.read_csv(path, sep="\t", usecols=lambda c: c in set(usecols), chunksize=chunksize)
    for chunk in reader:
        chunk = chunk.merge(truth_sub, on=["pair_id", "pair_row_index", "cell_type"], how="left")
        update_accumulators(acc, chunk, model, dataset)

    rows = []
    for (cell_type, pair_id, track_set, prediction_kind), vals in acc.items():
        required = next(allowed for name, allowed, _, _ in MODEL_TRACK_SETS[model] if name == track_set)
        required_bits = 0
        for mod in required:
            required_bits |= MODALITY_BITS[mod]
        if (int(vals["bits"]) & required_bits) != required_bits:
            continue
        if int(vals["count"]) == 0:
            continue
        rows.append(
            {
                "dataset": dataset,
                "cell_type": cell_type,
                "pair_id": pair_id,
                "model": model,
                "model_label": MODEL_DIRS[model]["label"],
                "track_set": track_set,
                "prediction_kind": prediction_kind,
                "predicted_epsilon": float(vals["sum"]) / int(vals["count"]),
                "n_tracks": int(vals["count"]),
            }
        )
    scores = pd.DataFrame(rows)
    if scores.empty:
        return scores
    scores = scores.merge(truth.drop(columns=["cell_type"], errors="ignore"), on="pair_id", how="left")
    return scores


def truth_map() -> dict[str, tuple[str, str, str]]:
    return {
        "abell_mpra_epsilon": ("abell", "raw_did", "Abell MPRA epsilon"),
        "siraj_style_activity_recode_epsilon": (
            "siraj",
            "siraj_style_activity_recode",
            "Siraj-style full activity recode",
        ),
        "siraj_mpra_epsilon": ("siraj", "siraj_official_mpra_epsilon", "Siraj official MPRA epsilon subset"),
    }


def summarize_correlations(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for truth_col, (dataset, pred_kind, truth_label) in truth_map().items():
        sub = scores[(scores["dataset"].eq(dataset)) & (scores["prediction_kind"].eq(pred_kind))].copy()
        if truth_col not in sub.columns:
            continue
        sub = sub.dropna(subset=[truth_col, "predicted_epsilon"])
        for (cell_type, model, track_set), group in sub.groupby(["cell_type", "model", "track_set"], dropna=False):
            rows.append(
                {
                    "dataset": dataset,
                    "truth": truth_col,
                    "truth_label": truth_label,
                    "cell_type": cell_type,
                    "model": model,
                    "model_label": MODEL_DIRS[model]["label"],
                    "track_set": track_set,
                    "n_pairs": int(len(group)),
                    "mean_n_tracks_per_pair": float(group["n_tracks"].mean()),
                    "pearson_r": safe_corr(group["predicted_epsilon"], group[truth_col], "pearson"),
                    "spearman_r": safe_corr(group["predicted_epsilon"], group[truth_col], "spearman"),
                }
            )
        for (model, track_set), group in sub.groupby(["model", "track_set"], dropna=False):
            rows.append(
                {
                    "dataset": dataset,
                    "truth": truth_col,
                    "truth_label": truth_label,
                    "cell_type": "ALL",
                    "model": model,
                    "model_label": MODEL_DIRS[model]["label"],
                    "track_set": track_set,
                    "n_pairs": int(len(group)),
                    "mean_n_tracks_per_pair": float(group["n_tracks"].mean()),
                    "pearson_r": safe_corr(group["predicted_epsilon"], group[truth_col], "pearson"),
                    "spearman_r": safe_corr(group["predicted_epsilon"], group[truth_col], "spearman"),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["dataset", "truth", "cell_type", "model", "track_set"])
    return out


def plot_trackset_panel(summary: pd.DataFrame, dataset: str, truth: str, outdir: Path, tag: str) -> None:
    sub = summary[(summary["dataset"].eq(dataset)) & (summary["truth"].eq(truth))].copy()
    if sub.empty:
        return
    cells = [c for c in sorted(sub["cell_type"].dropna().unique()) if c != "ALL"]
    if len(cells) > 1 and "ALL" in set(sub["cell_type"]):
        cells.append("ALL")
    elif len(cells) == 1:
        cells = cells

    active = []
    for model in ["enformer", "alphagenome_pt", "borzoi"]:
        for track_set, _, color, hatch in MODEL_TRACK_SETS[model]:
            if ((sub["model"].eq(model)) & (sub["track_set"].eq(track_set))).any():
                active.append((model, track_set, color, hatch))

    x = np.arange(len(cells)) * 1.45
    width = min(0.075, 0.88 / max(1, len(active)))
    offsets = (np.arange(len(active)) - (len(active) - 1) / 2) * width
    fig_w = max(7.2, 1.8 * len(cells) + 4.2)
    fig, ax = plt.subplots(figsize=(fig_w, 6.2))
    for i, (model, track_set, color, hatch) in enumerate(active):
        vals = []
        for cell in cells:
            hit = sub[sub["cell_type"].eq(cell) & sub["model"].eq(model) & sub["track_set"].eq(track_set)]
            vals.append(float(hit["spearman_r"].iloc[0]) if not hit.empty else np.nan)
        ax.bar(
            x + offsets[i],
            vals,
            width=width,
            color=color,
            hatch=hatch,
            edgecolor="#1d1d1d",
            linewidth=0.35,
            label=f"{MODEL_DIRS[model]['label']}: {track_set}",
        )
    finite = sub["spearman_r"].replace([np.inf, -np.inf], np.nan).dropna()
    ymax = max(0.2, float(finite.max()) + 0.08) if len(finite) else 0.2
    ymin = min(-0.2, float(finite.min()) - 0.08) if len(finite) else -0.2
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cells, fontsize=10)
    ax.set_ylabel("Spearman R")
    ax.set_ylim(ymin, ymax)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    title = sub["truth_label"].iloc[0]
    ax.set_title(f"{title}: pair-level four-haplotype benchmark")
    fig.legend(loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.04))
    fig.text(
        0.5,
        0.01,
        "Bars are correlations between observed pair interaction epsilon and model-predicted epsilon averaged over tracks in the named track set.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{tag}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_best_by_model(summary: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    best = (
        summary.dropna(subset=["spearman_r"])
        .sort_values("spearman_r", ascending=False)
        .groupby(["dataset", "truth", "truth_label", "cell_type", "model", "model_label"], as_index=False)
        .first()
    )
    best.to_csv(outdir / "pair_level_best_trackset_by_model.tsv", sep="\t", index=False)
    plot_rows = []
    for truth_col, (dataset, _, truth_label) in truth_map().items():
        cells = [c for c in sorted(best[(best["dataset"].eq(dataset)) & (best["truth"].eq(truth_col))]["cell_type"].unique())]
        cells = [c for c in cells if c != "ALL"] + (["ALL"] if "ALL" in cells else [])
        for cell in cells:
            plot_rows.append((dataset, truth_col, truth_label, cell))
    labels = [f"{truth_label.replace(' MPRA epsilon', '')}\n{cell}" for _, _, truth_label, cell in plot_rows]
    models = ["enformer", "alphagenome_pt", "borzoi"]
    colors = {"enformer": "#38a854", "alphagenome_pt": "#a855f7", "borzoi": "#2f63b7"}
    x = np.arange(len(plot_rows)) * 1.1
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(12, len(plot_rows) * 0.85), 6.4))
    for j, model in enumerate(models):
        vals = []
        labels_track = []
        for dataset, truth_col, _, cell in plot_rows:
            hit = best[
                best["dataset"].eq(dataset)
                & best["truth"].eq(truth_col)
                & best["cell_type"].eq(cell)
                & best["model"].eq(model)
            ]
            vals.append(float(hit["spearman_r"].iloc[0]) if not hit.empty else np.nan)
            labels_track.append(str(hit["track_set"].iloc[0]) if not hit.empty else "")
        bars = ax.bar(
            x + (j - 1) * width,
            vals,
            width=width,
            color=colors[model],
            edgecolor="#1d1d1d",
            linewidth=0.4,
            label=MODEL_DIRS[model]["label"],
        )
        for bar, track in zip(bars, labels_track):
            if not np.isfinite(bar.get_height()):
                continue
            y = bar.get_height()
            offset = 0.012 if y >= 0 else -0.012
            va = "bottom" if y >= 0 else "top"
            label = track.replace("DNase+", "D+").replace("+CAGE", "+C").replace("+RNA", "+R")
            ax.text(bar.get_x() + bar.get_width() / 2, y + offset, label, ha="center", va=va, fontsize=7, rotation=90)
    finite = best["spearman_r"].replace([np.inf, -np.inf], np.nan).dropna()
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Best Spearman R")
    ax.set_ylim(min(-0.25, float(finite.min()) - 0.08), max(0.25, float(finite.max()) + 0.12))
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Pair-level benchmark: best track set per model")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"pair_level_best_trackset_by_model.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return best


def plot_groundtruth_comparison(abell_truth: pd.DataFrame, siraj_truth: pd.DataFrame, table_dir: Path, plot_dir: Path) -> None:
    rows = []

    def add_rows(dataset: str, comparison: str, df: pd.DataFrame, x_col: str, y_col: str) -> None:
        sub = df[["pair_id", "cell_type", x_col, y_col]].copy()
        sub = sub.rename(columns={x_col: "x_value", y_col: "y_value"})
        sub["dataset"] = dataset
        sub["comparison"] = comparison
        sub["x_column"] = x_col
        sub["y_column"] = y_col
        rows.append(sub)

    add_rows(
        "abell",
        "processed activity epsilon vs paper epsilon",
        abell_truth,
        "observed_epsilon_from_activity",
        "abell_mpra_epsilon",
    )
    add_rows(
        "siraj",
        "raw activity DID vs official paper epsilon",
        siraj_truth,
        "observed_epsilon_from_activity",
        "siraj_mpra_epsilon",
    )
    add_rows(
        "siraj",
        "Siraj-style activity recode vs official paper epsilon",
        siraj_truth,
        "siraj_style_activity_recode_epsilon",
        "siraj_mpra_epsilon",
    )
    long = pd.concat(rows, ignore_index=True)
    long.to_csv(table_dir / "pair_level_groundtruth_comparison_points.tsv", sep="\t", index=False)

    summary_rows = []
    for (dataset, comparison, x_col, y_col), sub in long.groupby(
        ["dataset", "comparison", "x_column", "y_column"], dropna=False
    ):
        valid = sub.dropna(subset=["x_value", "y_value"])
        diff = valid["y_value"] - valid["x_value"]
        summary_rows.append(
            {
                "dataset": dataset,
                "comparison": comparison,
                "x_column": x_col,
                "y_column": y_col,
                "n_pairs": int(len(valid)),
                "pearson_r": safe_corr(valid["x_value"], valid["y_value"], "pearson"),
                "spearman_r": safe_corr(valid["x_value"], valid["y_value"], "spearman"),
                "median_abs_diff_y_minus_x": float(diff.abs().median()) if len(valid) else np.nan,
                "max_abs_diff_y_minus_x": float(diff.abs().max()) if len(valid) else np.nan,
            }
        )
    gt_summary = pd.DataFrame(summary_rows)
    gt_summary.to_csv(table_dir / "pair_level_groundtruth_comparison_summary.tsv", sep="\t", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (_, row) in zip(axes, gt_summary.iterrows()):
        pts = long[
            long["dataset"].eq(row["dataset"])
            & long["comparison"].eq(row["comparison"])
            & long["x_column"].eq(row["x_column"])
            & long["y_column"].eq(row["y_column"])
        ].dropna(subset=["x_value", "y_value"])
        ax.scatter(pts["x_value"], pts["y_value"], s=12, alpha=0.55, color="#356c9f", edgecolors="none")
        if len(pts):
            lo = float(np.nanmin([pts["x_value"].min(), pts["y_value"].min()]))
            hi = float(np.nanmax([pts["x_value"].max(), pts["y_value"].max()]))
            pad = (hi - lo) * 0.05 if hi > lo else 0.1
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#222222", linewidth=0.8)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f"{row['dataset'].title()}\n{row['comparison']}", fontsize=10)
        ax.set_xlabel(str(row["x_column"]))
        ax.set_ylabel(str(row["y_column"]))
        ax.text(
            0.04,
            0.96,
            f"n={int(row['n_pairs']):,}\nPearson={row['pearson_r']:.3f}\nSpearman={row['spearman_r']:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
        )
        ax.grid(color="#dddddd", linewidth=0.5)
        ax.set_axisbelow(True)
    fig.suptitle("Pair-Level Ground Truth Consistency Checks", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("png", "pdf"):
        fig.savefig(plot_dir / f"pair_level_groundtruth_comparison.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def summarize_per_gene(
    scores: pd.DataFrame,
    pair_gene: pd.DataFrame,
    min_pairs: int,
    table_dir: Path,
) -> pd.DataFrame:
    scored = scores.merge(pair_gene, on=["dataset", "cell_type", "pair_id"], how="inner")
    scored.to_csv(table_dir / "pair_level_trackset_pair_scores_with_gene.tsv.gz", sep="\t", index=False, compression="gzip")

    rows = []
    for truth_col, (dataset, pred_kind, truth_label) in truth_map().items():
        sub = scored[(scored["dataset"].eq(dataset)) & (scored["prediction_kind"].eq(pred_kind))].copy()
        if truth_col not in sub.columns:
            continue
        sub = sub.dropna(subset=[truth_col, "predicted_epsilon", "gene_id"])
        group_cols = ["dataset", "truth", "truth_label", "cell_type", "gene_id", "gene_name", "model", "model_label", "track_set"]
        sub["truth"] = truth_col
        sub["truth_label"] = truth_label
        for key, group in sub.groupby(group_cols, dropna=False, sort=True):
            n_pairs = group["pair_id"].nunique()
            if n_pairs < min_pairs:
                continue
            rows.append(
                {
                    **dict(zip(group_cols, key, strict=True)),
                    "n_pairs": int(n_pairs),
                    "mean_n_tracks_per_pair": float(group["n_tracks"].mean()),
                    "pearson_r": safe_corr(group["predicted_epsilon"], group[truth_col], "pearson"),
                    "spearman_r": safe_corr(group["predicted_epsilon"], group[truth_col], "spearman"),
                }
            )
    per_gene = pd.DataFrame(rows)
    if not per_gene.empty:
        per_gene = per_gene.sort_values(["dataset", "truth", "cell_type", "gene_name", "model", "track_set"])
    per_gene.to_csv(table_dir / "pair_level_per_gene_trackset_correlations.tsv", sep="\t", index=False)
    return per_gene


def plot_per_gene_heatmaps(per_gene: pd.DataFrame, plot_dir: Path, top_genes: int) -> None:
    if per_gene.empty:
        return
    ordered_cols = [
        (model, track_set)
        for model in ["enformer", "alphagenome_pt", "borzoi"]
        for track_set, _, _, _ in MODEL_TRACK_SETS[model]
        if ((per_gene["model"].eq(model)) & (per_gene["track_set"].eq(track_set))).any()
    ]
    for (dataset, truth, truth_label, cell_type), sub in per_gene.groupby(
        ["dataset", "truth", "truth_label", "cell_type"], dropna=False, sort=True
    ):
        gene_sizes = (
            sub.groupby(["gene_id", "gene_name"], dropna=False)["n_pairs"]
            .max()
            .sort_values(ascending=False)
            .head(top_genes)
        )
        if gene_sizes.empty:
            continue
        gene_index = list(gene_sizes.index)
        matrix = np.full((len(gene_index), len(ordered_cols)), np.nan)
        for i, (gene_id, gene_name) in enumerate(gene_index):
            for j, (model, track_set) in enumerate(ordered_cols):
                hit = sub[
                    sub["gene_id"].eq(gene_id)
                    & sub["model"].eq(model)
                    & sub["track_set"].eq(track_set)
                ]
                if not hit.empty:
                    matrix[i, j] = float(hit["spearman_r"].iloc[0])
        finite = matrix[np.isfinite(matrix)]
        if finite.size == 0:
            continue
        vmax = max(0.15, float(np.nanpercentile(np.abs(finite), 95)))
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#eeeeee")

        fig_w = max(12.0, 0.62 * len(ordered_cols) + 4.8)
        fig_h = max(5.5, 0.28 * len(gene_index) + 2.2)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)
        row_labels = [f"{gene_name} ({int(gene_sizes.loc[(gene_id, gene_name)])})" for gene_id, gene_name in gene_index]
        col_labels = [f"{MODEL_DIRS[model]['label']}\n{track}" for model, track in ordered_cols]
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=7)
        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=7.5)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{truth_label}: per-gene pair-level Spearman R ({cell_type})", fontsize=11)
        cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.015)
        cbar.set_label("Spearman R")
        fig.tight_layout()
        safe = (
            f"pair_level_per_gene_{dataset}_{truth}_{cell_type}"
            .replace(" ", "_")
            .replace("/", "_")
            .replace("+", "plus")
            .replace("-", "_")
        )
        for ext in ("png", "pdf"):
            fig.savefig(plot_dir / f"{safe}_heatmap.{ext}", dpi=220, bbox_inches="tight")
        plt.close(fig)


def write_readme(outdir: Path, share_dir: Path, summary: pd.DataFrame, scores: pd.DataFrame) -> None:
    lines = [
        "# Pair-Level MPRA Prediction Benchmark",
        "",
        "This folder contains final plots and source tables for the Abell and Siraj pair-level four-haplotype MPRA benchmark.",
        "",
        "## What Is Being Plotted",
        "",
        "For each pair of variants, the prediction pipeline scored four haplotype sequences:",
        "",
        "- `S00`: both variants reference",
        "- `S10`: variant 1 alternate, variant 2 reference",
        "- `S01`: variant 1 reference, variant 2 alternate",
        "- `S11`: both variants alternate",
        "",
        "The raw model interaction score is `S11 - S10 - S01 + S00`. For Siraj-style recoding, the four haplotypes are reoriented so the lowest-activity haplotype is the `dec.dec` baseline before computing epsilon.",
        "",
        "Track-set bars average predicted epsilon across tracks of the named modalities and then correlate those per-pair predictions with MPRA epsilon.",
        "",
        "## Truth Columns",
        "",
        "- Abell: `abell_mpra_epsilon`, equivalent to `activity_joint - activity_var1 - activity_var2` in the processed table.",
        "- Siraj full approximation: `siraj_style_activity_recode_epsilon`, computed from the four activity columns after Siraj-style lowest-haplotype recoding.",
        "- Siraj official subset: `siraj_mpra_epsilon`, the paper-provided epsilon available only for paper-called interacting pairs.",
        "",
        "## Models And Track Sets",
        "",
        "- Enformer: DNase, DNase+H3K, CAGE, DNase+H3K+CAGE.",
        "- AlphaGenome 16kb: DNase, DNase+H3K, CAGE, DNase+H3K+CAGE.",
        "- Borzoi: DNase, DNase+H3K, RNA, DNase+H3K+RNA.",
        "",
        "## Files",
        "",
        "- `plots/abell_pair_level_trackset_spearman.png`: Abell pair-level Spearman correlations by model and track set.",
        "- `plots/siraj_pair_level_full_recode_trackset_spearman.png`: Siraj full approximation Spearman correlations by model, cell type, and track set.",
        "- `plots/siraj_pair_level_official_subset_trackset_spearman.png`: Siraj official subset Spearman correlations by model, cell type, and track set.",
        "- `plots/pair_level_best_trackset_by_model.png`: compact overview showing best track set per model.",
        "- `plots/pair_level_groundtruth_comparison.png`: QC plot comparing processed/activity-derived epsilon values against paper-provided epsilon values.",
        "- `plots/pair_level_per_gene_*_heatmap.png`: per annotated target gene heatmaps. Rows are genes, columns are model/track-set combinations, values are Spearman correlations within that gene group.",
        "- `tables/pair_level_trackset_correlations.tsv`: plotting summary table.",
        "- `tables/pair_level_best_trackset_by_model.tsv`: best track-set table used by the overview plot.",
        "- `tables/pair_level_trackset_pair_scores.tsv.gz`: per-pair predicted epsilon table used to compute correlations.",
        "- `tables/pair_level_groundtruth_comparison_summary.tsv`: correlations between alternative observed/ground-truth epsilon definitions.",
        "- `tables/pair_level_groundtruth_comparison_points.tsv`: points used by the ground-truth QC plot.",
        "- `tables/pair_level_pair_gene_map.tsv`: pair-to-annotated-target-gene map used for per-gene summaries.",
        "- `tables/pair_level_per_gene_trackset_correlations.tsv`: per-gene correlation table.",
        "- `tables/pair_level_trackset_pair_scores_with_gene.tsv.gz`: per-pair scores after expanding pairs to annotated genes.",
        "",
        "PDF versions of each plot are included next to the PNGs.",
        "",
        "## Inputs",
        "",
        "- Abell pair table: `${PROJECT_ROOT}/share/abell_mpra_hg38_full/abell_pair_level_table.hg38.tsv`",
        "- Siraj pair table: `${PROJECT_ROOT}/share/siraj_mpra_hg38_full/siraj_pair_level_table.hg38.tsv`",
        "- Siraj epsilon audit table: `${PROJECT_ROOT}/siraj_epsilon_audit/siraj_pair_level_table.with_official_haplos_ints.tsv`",
        "",
        "## Per-Gene Definition",
        "",
        "`Per gene` means per annotated target gene, not that the MPRA directly measured endogenous gene expression. Abell uses `gene_id`; Siraj uses `gene1`/`gene2`. Multi-gene annotations are split, so one pair can contribute to more than one gene group. Per-gene correlations are only reported for genes with at least the configured minimum number of observed pairs.",
        "",
        "## Regenerate",
        "",
        "Run:",
        "",
        "```bash",
        os.environ.get("CONDA_ENVS", ".") + "/analysis/bin/python \\",
        "  ${PROJECT_ROOT}/make_pair_level_prediction_plots.py",
        "```",
        "",
        f"Local working output: `{outdir}`",
        f"Shareable copy: `{share_dir}`",
        "",
        "## Quick Counts",
        "",
        f"- Per-pair score rows: {len(scores):,}",
        f"- Correlation rows: {len(summary):,}",
    ]
    (outdir / "README.md").write_text("\n".join(lines) + "\n")


def build_share_package(outdir: Path, share_dir: Path) -> None:
    share_dir.mkdir(parents=True, exist_ok=True)
    for sub in ["plots", "tables", "scripts", "input_files"]:
        (share_dir / sub).mkdir(parents=True, exist_ok=True)

    for path in (outdir / "plots").glob("*"):
        if path.suffix in {".png", ".pdf"}:
            shutil.copy2(path, share_dir / "plots" / path.name)
    for path in (outdir / "tables").glob("*"):
        if path.suffix in {".tsv", ".gz"} or path.name.endswith(".tsv.gz"):
            shutil.copy2(path, share_dir / "tables" / path.name)
    shutil.copy2(Path(__file__), share_dir / "scripts" / Path(__file__).name)
    for path in [ABELL_PAIR, SIRAJ_PAIR, SIRAJ_AUDIT]:
        if path.exists():
            shutil.copy2(path, share_dir / "input_files" / path.name)
    shutil.copy2(outdir / "README.md", share_dir / "README.md")


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    share_dir = Path(args.share_dir)
    plot_dir = outdir / "plots"
    table_dir = outdir / "tables"
    plot_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    abell_truth, siraj_truth = load_pair_truths()
    pair_gene = build_pair_gene_map(Path(args.gtf))
    pair_gene.to_csv(table_dir / "pair_level_pair_gene_map.tsv", sep="\t", index=False)
    plot_groundtruth_comparison(abell_truth, siraj_truth, table_dir, plot_dir)
    score_frames = []
    for model in ["enformer", "alphagenome_pt", "borzoi"]:
        score_frames.append(summarize_model_dataset(model, "abell", abell_truth, args.chunksize))
        score_frames.append(summarize_model_dataset(model, "siraj", siraj_truth, args.chunksize))
    scores = pd.concat(score_frames, ignore_index=True)
    scores.to_csv(table_dir / "pair_level_trackset_pair_scores.tsv.gz", sep="\t", index=False, compression="gzip")

    summary = summarize_correlations(scores)
    summary.to_csv(table_dir / "pair_level_trackset_correlations.tsv", sep="\t", index=False)
    per_gene = summarize_per_gene(scores, pair_gene, args.per_gene_min_pairs, table_dir)

    plot_trackset_panel(summary, "abell", "abell_mpra_epsilon", plot_dir, "abell_pair_level_trackset_spearman")
    plot_trackset_panel(
        summary,
        "siraj",
        "siraj_style_activity_recode_epsilon",
        plot_dir,
        "siraj_pair_level_full_recode_trackset_spearman",
    )
    plot_trackset_panel(
        summary,
        "siraj",
        "siraj_mpra_epsilon",
        plot_dir,
        "siraj_pair_level_official_subset_trackset_spearman",
    )
    plot_best_by_model(summary, table_dir)
    plot_per_gene_heatmaps(per_gene, plot_dir, args.per_gene_top_genes)
    for ext in ("png", "pdf"):
        src = table_dir / f"pair_level_best_trackset_by_model.{ext}"
        if src.exists():
            shutil.move(src, plot_dir / src.name)

    write_readme(outdir, share_dir, summary, scores)
    build_share_package(outdir, share_dir)

    print(f"wrote_local={outdir}")
    print(f"wrote_share={share_dir}")
    print(f"score_rows={len(scores)}")
    print(f"summary_rows={len(summary)}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
