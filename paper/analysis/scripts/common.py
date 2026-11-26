from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats


PROJECT = Path(os.environ.get("PROJECT_ROOT", "."))
# Released prediction tables (see paper/README.md, "Data roots").
PREDICTION_TABLES = Path(os.environ.get("PREDICTION_TABLES", PROJECT / "prediction_tables"))
SHARE = Path(os.environ.get("PREDICTION_TABLES_FULL", PROJECT / "prediction_tables_full"))
# Linear-probe results (per-model out-of-fold predictions and summary CSVs) written by paper/linear_probing.
PROBE_RESULTS = Path(os.environ.get("PROBE_RESULTS", PROJECT / "probe_results"))
OUT = Path(os.environ.get("PAPER_OUTPUTS", PROJECT / "paper_outputs"))
TABLES = OUT / "tables"
QC = OUT / "qc"

MODEL_ORDER = ["enformer", "borzoi", "alphagenome", "nt", "evo2"]
MODEL_LABELS = {
    "enformer": "Enformer",
    "borzoi": "Borzoi",
    "alphagenome": "AlphaGenome",
    "nt": "NT",
    "evo2": "Evo2",
}
DATASET_LABELS = {"abell": "Abell", "siraj": "Siraj"}

COLORS = {
    "enformer": "#4C78A8",
    "borzoi": "#72B7B2",
    "alphagenome": "#B279A2",
    "nt": "#F58518",
    "evo2": "#54A24B",
    "experiment": "#333333",
}


def ensure_dirs() -> None:
    for p in [
        OUT,
        OUT / "single_variant",
        OUT / "single_variant" / "cross_dataset",
        OUT / "single_variant" / "abell",
        OUT / "single_variant" / "abell" / "significant",
        OUT / "single_variant" / "abell" / "prioritization",
        OUT / "single_variant" / "siraj",
        OUT / "single_variant" / "siraj" / "significant",
        OUT / "single_variant" / "kircher",
        OUT / "single_variant" / "kircher" / "significant",
        OUT / "pairwise",
        OUT / "pairwise" / "cross_dataset",
        OUT / "pairwise" / "abell",
        OUT / "pairwise" / "abell" / "significant",
        OUT / "pairwise" / "siraj",
        OUT / "exemplars",
        OUT / "alphagenome_context",
        TABLES,
        QC,
    ]:
        p.mkdir(parents=True, exist_ok=True)


def read_table(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", low_memory=False, **kwargs)


def variant_key(chrom, pos, ref, alt) -> str:
    return f"{chrom}:{int(pos)}:{ref}:{alt}"


def add_variant_key(df: pd.DataFrame, chrom="chrom", pos="pos", ref="ref", alt="alt") -> pd.DataFrame:
    out = df.copy()
    out["variant_key"] = (
        out[chrom].astype(str)
        + ":"
        + pd.to_numeric(out[pos], errors="coerce").astype("Int64").astype(str)
        + ":"
        + out[ref].astype(str)
        + ":"
        + out[alt].astype(str)
    )
    return out


def normalize_cell_type_value(value) -> str:
    if pd.isna(value):
        return ""
    raw = str(value).strip()
    key = "".join(ch for ch in raw.upper() if ch.isalnum())
    mapping = {
        "GM12878": "GM12878",
        "A549": "A549",
        "HCT116": "HCT116",
        "HEPG2": "HepG2",
        "K562": "K562",
        "SKNSH": "SK-N-SH",
    }
    return mapping.get(key, raw)


def normalize_cell_type_column(df: pd.DataFrame, column: str = "cell_type") -> pd.DataFrame:
    out = df.copy()
    if column in out.columns:
        out[column] = out[column].map(normalize_cell_type_value)
    return out


def corr_stats(x, y) -> Dict[str, float]:
    z = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(z) < 3:
        return {
            "n": len(z),
            "spearman_rho": np.nan,
            "spearman_p": np.nan,
            "pearson_r": np.nan,
            "pearson_p": np.nan,
        }
    sr = stats.spearmanr(z["x"], z["y"])
    pr = stats.pearsonr(z["x"], z["y"])
    return {
        "n": int(len(z)),
        "spearman_rho": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
    }


def save_fig(fig, path_no_ext: Path) -> None:
    fig.tight_layout()
    fig.savefig(path_no_ext.with_suffix(".pdf"))
    fig.savefig(path_no_ext.with_suffix(".png"), dpi=300)


def load_single_ground_truth(dataset: str) -> pd.DataFrame:
    if dataset == "abell":
        path = PROJECT / "share/abell_mpra_hg38_full/abell_single_variant_table.hg38.full.long.tsv.gz"
        use = [
            "variant_hg38",
            "hg38_chrom",
            "hg38_pos",
            "hg38_ref",
            "hg38_alt",
            "cell_type",
            "pool",
            "geneID",
            "haplo",
            "log2FoldChange_allele",
            "log2FoldChange_expr",
            "padj_allele",
            "padj_expr",
        ]
        df = read_table(path, usecols=lambda c: c in use)
        df["experimental_effect"] = pd.to_numeric(df["log2FoldChange_allele"], errors="coerce")
        df["experimental_effect_alt"] = pd.to_numeric(df.get("log2FoldChange_expr"), errors="coerce")
        df["effect_definition"] = "log2FoldChange_allele"
    elif dataset == "siraj":
        path = PROJECT / "share/siraj_mpra_hg38_full/siraj_single_variant_table.hg38.full.long.tsv.gz"
        use = [
            "variant_hg38",
            "hg38_chrom",
            "hg38_pos",
            "hg38_ref",
            "hg38_alt",
            "cell_type",
            "active",
            "emVar",
            "Active (any cell-type)",
            "emVar (any cell-type)",
            "log2FC_activity",
            "log2Skew",
            "log2Skew_SE",
            "log2Skew_FDR",
        ]
        df = read_table(path, usecols=lambda c: c in use)
        df["experimental_effect"] = pd.to_numeric(df["log2Skew"], errors="coerce")
        df["experimental_effect_alt"] = pd.to_numeric(df.get("log2FC_activity"), errors="coerce")
        df["effect_definition"] = "log2Skew"
    else:
        raise ValueError(dataset)

    df = normalize_cell_type_column(df)
    df["variant_key"] = (
        df["hg38_chrom"].astype(str)
        + ":"
        + pd.to_numeric(df["hg38_pos"], errors="coerce").astype("Int64").astype(str)
        + ":"
        + df["hg38_ref"].astype(str)
        + ":"
        + df["hg38_alt"].astype(str)
    )
    group_cols = ["variant_key", "cell_type"]
    meta_cols = [c for c in df.columns if c not in group_cols]
    agg = {}
    for c in meta_cols:
        if c in {"experimental_effect", "experimental_effect_alt"} or pd.api.types.is_numeric_dtype(df[c]):
            agg[c] = "mean"
        else:
            agg[c] = "first"
    return df.groupby(group_cols, as_index=False).agg(agg)


def pair_id_series(dataset: str, n: int) -> List[str]:
    return [f"{dataset}_pair_{i:05d}" for i in range(n)]


def load_pair_ground_truth(dataset: str) -> pd.DataFrame:
    if dataset == "abell":
        path = PROJECT / "abell_pair_level_table.hg38.tsv"
        df = read_table(path)
        df = normalize_cell_type_column(df)
        df["pair_id"] = pair_id_series("abell", len(df))
        df["y_ref"] = 0.0
        df["y_a"] = pd.to_numeric(df["activity_var1"], errors="coerce")
        df["y_b"] = pd.to_numeric(df["activity_var2"], errors="coerce")
        df["y_ab"] = pd.to_numeric(df["activity_joint"], errors="coerce")
        df["I_exp_from_activity"] = (
            df["y_ab"]
            - df["y_a"]
            - df["y_b"]
            + df["y_ref"]
        )
        df["I_exp"] = pd.to_numeric(df["mpra_epsilon"], errors="coerce")
        df["I_exp_fallback"] = df["I_exp"].fillna(df["I_exp_from_activity"])
        df["label_epistatic"] = df["abell_non_additive_flag"].astype(str).str.lower().isin(["true", "1", "yes"])
        n_positive = int(df["label_epistatic"].sum())
        if n_positive != 19:
            raise ValueError(
                "Abell label invariant failed: expected 19 official non-additive positives, "
                f"found {n_positive}. The table may contain deprecated joint-haplotype labels."
            )
        df["activity_expr_original"] = pd.to_numeric(df["activity_expr"], errors="coerce")
    elif dataset == "siraj":
        path = PROJECT / "siraj_pair_level_table.hg38.tsv"
        df = read_table(path)
        df = normalize_cell_type_column(df)
        df["pair_id"] = pair_id_series("siraj", len(df))
        df["I_exp_from_activity"] = (
            pd.to_numeric(df["activity_altalt"], errors="coerce")
            - pd.to_numeric(df["activity_altref"], errors="coerce")
            - pd.to_numeric(df["activity_refalt"], errors="coerce")
            + pd.to_numeric(df["activity_refref"], errors="coerce")
        )
        df["I_exp"] = pd.to_numeric(df["mpra_epsilon"], errors="coerce")
        df["I_exp_fallback"] = df["I_exp"].fillna(df["I_exp_from_activity"])
        df["label_epistatic"] = df["siraj_non_additive_flag"].astype(str).str.lower().isin(["true", "1", "yes"])
        df = df.rename(
            columns={
                "activity_refref": "y_ref",
                "activity_altref": "y_a",
                "activity_refalt": "y_b",
                "activity_altalt": "y_ab",
            }
        )
    else:
        raise ValueError(dataset)
    if "distance" not in df.columns:
        df["distance"] = (pd.to_numeric(df["pos2"], errors="coerce") - pd.to_numeric(df["pos1"], errors="coerce")).abs()
    return df


def load_pair_model_scores(dataset: str, model: str) -> Tuple[pd.DataFrame, str]:
    # Zero-shot pair tables live under SHARE/pair_haplotype/zero_shot/{dataset}/{model}/.
    if model in {"enformer", "borzoi", "alphagenome"}:
        path = SHARE / "pair_haplotype" / "zero_shot" / dataset / model / "pair_summary.tsv"
        df = read_table(path)
        df = normalize_cell_type_column(df)
        score_col = "median_predicted_epsilon" if "median_predicted_epsilon" in df.columns else "mean_predicted_epsilon"
        return df[["pair_id", "cell_type", "mean_predicted_epsilon", score_col]].rename(columns={score_col: "I_model"}), (
            f"{score_col} from pair_summary.tsv; mean_predicted_epsilon is retained in source"
        )

    if model == "nt":
        if dataset == "siraj":
            wide_path = SHARE / "pair_haplotype" / "zero_shot" / dataset / "nt" / "prediction_pair_row_level.tsv.gz"
        else:
            wide_path = SHARE / "pair_haplotype" / "zero_shot" / dataset / "nt" / "prediction_pair.tsv.gz"
        std_path = SHARE / "pair_haplotype" / "zero_shot" / dataset / "nt" / f"nt_{dataset}_standardized_pair_haplotype_predictions.tsv.gz"
    elif model == "evo2":
        if dataset == "siraj":
            wide_path = SHARE / "pair_haplotype" / "zero_shot" / dataset / "evo2" / "prediction_pair_row_level.tsv.gz"
        else:
            wide_path = SHARE / "pair_haplotype" / "zero_shot" / dataset / "evo2" / "prediction_pair.tsv.gz"
        std_path = SHARE / "pair_haplotype" / "zero_shot" / dataset / "evo2" / f"evo2_{dataset}_standardized_pair_haplotype_predictions.tsv.gz"
    else:
        raise ValueError(model)
    if wide_path.exists():
        df = read_table(wide_path)
        df = normalize_cell_type_column(df)
        if "predicted_epsilon" in df.columns:
            df["I_model"] = pd.to_numeric(df["predicted_epsilon"], errors="coerce")
        else:
            for c in ["S00", "S10", "S01", "S11"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df["I_model"] = df["S11"] - df["S10"] - df["S01"] + df["S00"]
        if "cell_type" not in df.columns:
            df["cell_type"] = ""
        keep = [c for c in ["pair_id", "cell_type", "S00", "S10", "S01", "S11", "I_model"] if c in df.columns]
        return df[keep], (
            "computed/read from wide row-level four-haplotype prediction table: S11 - S10 - S01 + S00"
        )

    long = read_table(std_path)
    long["haplotype_norm"] = long["haplotype"].astype(str).str.lower().replace({"a": "a", "b": "b", "ab": "ab"})
    idx = ["pair_id"]
    if "cell_type" in long.columns and long["cell_type"].notna().any():
        idx.append("cell_type")
    piv = long.pivot_table(index=idx, columns="haplotype_norm", values="prediction", aggfunc="mean").reset_index()
    for c in ["ref", "a", "b", "ab"]:
        if c not in piv.columns:
            piv[c] = np.nan
    piv["I_model"] = piv["ab"] - piv["a"] - piv["b"] + piv["ref"]
    if "cell_type" not in piv.columns:
        piv["cell_type"] = ""
    return piv[["pair_id", "cell_type", "ref", "a", "b", "ab", "I_model"]], (
        "computed from standardized long haplotype predictions: ab - a - b + ref"
    )


def load_pair_interactions(
    dataset: str,
    siraj_truth_mode: str = "full_activity_recode",
) -> Tuple[pd.DataFrame, List[Dict[str, object]], Dict[str, str]]:
    gt = load_pair_ground_truth(dataset)
    if dataset == "siraj":
        if siraj_truth_mode == "official_subset":
            gt = gt[gt["I_exp"].notna()].copy()
            gt["I_exp_fallback"] = gt["I_exp"]
            gt["I_exp_source"] = "siraj_official_mpra_epsilon"
        elif siraj_truth_mode == "full_activity_recode":
            gt = gt.copy()
            gt["I_exp_source"] = np.where(
                gt["I_exp"].notna(),
                "siraj_official_mpra_epsilon",
                "siraj_style_activity_recode_epsilon",
            )
        else:
            raise ValueError(f"unknown siraj_truth_mode: {siraj_truth_mode}")
    else:
        gt = gt.copy()
        gt["I_exp_source"] = np.where(
            gt["I_exp"].notna(),
            "abell_official_mpra_epsilon",
            "abell_activity_epsilon",
        )
    merged = gt[
        [
            "pair_id",
            "variant1",
            "variant2",
            "cell_type",
            "chrom1",
            "pos1",
            "chrom2",
            "pos2",
            "distance",
            "y_ref",
            "y_a",
            "y_b",
            "y_ab",
            "I_exp",
            "I_exp_from_activity",
            "I_exp_fallback",
            "I_exp_source",
            "label_epistatic",
        ]
    ].copy()
    qc_rows = []
    defs = {}
    for model in MODEL_ORDER:
        pred, definition = load_pair_model_scores(dataset, model)
        defs[model] = definition
        if dataset == "siraj" and pred["cell_type"].astype(str).str.len().gt(0).any():
            merged = merged.merge(
                pred[["pair_id", "cell_type", "I_model"]].rename(columns={"I_model": f"I_{model}"}),
                on=["pair_id", "cell_type"],
                how="left",
            )
            note = "joined by pair_id and cell_type"
        else:
            pred_small = pred.groupby("pair_id", as_index=False)["I_model"].mean()
            merged = merged.merge(
                pred_small.rename(columns={"I_model": f"I_{model}"}),
                on="pair_id",
                how="left",
            )
            note = "joined by pair_id; cell_type ignored or unavailable for sequence-only model"
        n_total = len(gt)
        n_missing = int(merged[f"I_{model}"].isna().sum())
        qc_rows.append(
            {
                "dataset": dataset,
                "analysis": "pairwise_epistasis",
                "model": model,
                "n_total": n_total,
                "n_used": int(merged[["I_exp_fallback", f"I_{model}"]].dropna().shape[0]),
                "n_missing": n_missing,
                "fraction_missing": n_missing / n_total if n_total else np.nan,
                "notes": f"{note}; siraj_truth_mode={siraj_truth_mode}" if dataset == "siraj" else note,
            }
        )
    return merged, qc_rows, defs


def write_qc(rows: Iterable[Dict[str, object]], append: bool = True) -> None:
    path = QC / "figure_input_qc.tsv"
    df = pd.DataFrame(list(rows))
    if append and path.exists():
        old = pd.read_csv(path, sep="\t")
        df = pd.concat([old, df], ignore_index=True)
        df = df.drop_duplicates(["dataset", "analysis", "model", "notes"], keep="last")
    df.to_csv(path, sep="\t", index=False)


def downsample_for_plot(df: pd.DataFrame, max_points: int = 250000, seed: int = 13) -> pd.DataFrame:
    if len(df) <= max_points:
        return df
    return df.sample(max_points, random_state=seed)
