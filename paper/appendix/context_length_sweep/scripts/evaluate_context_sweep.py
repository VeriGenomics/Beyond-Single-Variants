#!/usr/bin/env python3
"""Score the AlphaGenome context-length sweep with the paper's own T2/T3 code.

Nothing about the evaluation is re-implemented: the paper's figure/table modules
(paper/analysis/scripts/22_combined_pairwise_scatter.py -> T2,
23_combined_epistasis_pr.py -> T3, both used by 32_table1.py) are imported unchanged
and only the two functions that *load AlphaGenome's pair scores* are redirected to a
given context width's merged files:
  * common.load_pair_model_scores(dataset, "alphagenome")   -> pair_summary.tsv (T3: |median eps|)
  * m22.load_modality_balanced_pair_scores(dataset)         -> raw_all_scored_tracks_pair_long.tsv.gz
                                                               (T2: 0.5*mean(DNase/ATAC eps) + 0.5*mean(H3K eps))
Enformer/Borzoi/NT/Evo2, labels, canonical pair sets, distance baseline and the
linear-probe side are all read from their original locations.

Config "paper_16kb" uses the original share files (no redirection) and must reproduce
tables/table1_siraj.tsv exactly; this is asserted.

Also reports, as a clearly separate supplementary readout, a single-variant (T1-style)
Spearman on the variants that make up the pairs, using the marginal effects
(S10-S00, S01-S00) from the same four-haplotype runs, modality-balanced the same way.
"""

from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SWEEP = (_PT / "context_length_sweep")
FIG_SCRIPTS = (_PAPER / "analysis/scripts")
sys.path.insert(0, str(FIG_SCRIPTS))

import common  # noqa: E402
from common import TABLES, normalize_cell_type_column  # noqa: E402
from common_sets import load_sv_set  # noqa: E402

WIDTH_BP = {"16kb": 2**14, "100kb": 2**17, "300kb": 2**18, "500kb": 2**19, "1mb": 2**20}
TRACK_MODELS = ["enformer", "borzoi", "alphagenome"]
N_BOOT = 1000
SEED = 13


def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, FIG_SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m22 = load_script("fig3", "22_combined_pairwise_scatter.py")
m23 = load_script("fig4", "23_combined_epistasis_pr.py")
primary = load_script("primary_mb", "26_primary_modality_balanced_correlations.py")

ORIG_PAIR_ROOT = primary.PAIR_ROOT
_orig_load_pair_model_scores = common.load_pair_model_scores
CURRENT: dict[str, Path | None] = {"abell": None, "siraj": None}
_balanced_cache: dict[str, pd.DataFrame] = {}


def ag_dir(dataset: str, width: str) -> Path:
    return SWEEP / "predictions" / dataset / width / "merged"


def patched_load_pair_model_scores(dataset: str, model: str):
    src = CURRENT.get(dataset)
    if model != "alphagenome" or src is None:
        return _orig_load_pair_model_scores(dataset, model)
    df = normalize_cell_type_column(common.read_table(src / "pair_summary.tsv"))
    return df[["pair_id", "cell_type", "mean_predicted_epsilon", "median_predicted_epsilon"]].rename(
        columns={"median_predicted_epsilon": "I_model"}
    ), f"median_predicted_epsilon from {src}/pair_summary.tsv"


def balanced(path: Path, dataset: str, model: str) -> pd.DataFrame:
    key = str(path)
    if key not in _balanced_cache:
        _balanced_cache[key] = primary.read_pair_balanced(path, dataset, model, 500_000)
    return _balanced_cache[key]


def patched_modality_balanced(dataset: str) -> pd.DataFrame:
    frames = []
    for model in TRACK_MODELS:
        src = CURRENT.get(dataset) if model == "alphagenome" else None
        path = (src if src is not None else ORIG_PAIR_ROOT / dataset / model) / "raw_all_scored_tracks_pair_long.tsv.gz"
        frames.append(balanced(path, dataset, model))
    return normalize_cell_type_column(pd.concat(frames, ignore_index=True))


common.load_pair_model_scores = patched_load_pair_model_scores
m22.load_modality_balanced_pair_scores = patched_modality_balanced


def rho(x, y) -> float:
    return float(spearmanr(x, y)[0])


# Siraj epsilon sign convention. The paper's T2 target (Siraj released epsilon) is sign-recoded by
# measured activity order; models predict the ref/alt contrast. T2 is reported against both: the released
# target (reproduces Table 1, asserted below) and the sign-harmonised ref/alt target (primary from now on).
SIGN_TABLE = SWEEP.parent / "siraj_epsilon_sign_fix" / "siraj_official_epsilon_sign_table.tsv"
_st = pd.read_csv(SIGN_TABLE, sep="\t")
SIRAJ_EPS = {(a, b): (float(r), float(h)) for a, b, r, h in
             zip(_st["variant1"], _st["variant2"], _st["mpra_epsilon_siraj_released"], _st["mpra_epsilon_refalt"])}
POP_SIRAJ_T2_REFALT = "official non-additive pairs, sign-harmonised ref/alt epsilon (siraj_epsilon_sign_fix)"


def _convert(d: pd.DataFrame, want: int) -> np.ndarray:
    """Convention-agnostic: each measured value must equal either the released or the ref/alt value for its pair
    (inputs may be pre- or post-fix, e.g. after common sets are rebuilt from the harmonised root table).
    want=0 -> released, want=1 -> ref/alt."""
    out = []
    for v, a, b in zip(d["I_exp_fallback"].to_numpy(float), d["variant1"], d["variant2"]):
        rel, ra = SIRAJ_EPS[(a, b)]
        if not (abs(v - rel) < 1e-9 or abs(v - ra) < 1e-9):
            raise AssertionError(f"measured eps {v} for {(a, b)} matches neither released {rel} nor ref/alt {ra}")
        out.append((rel, ra)[want])
    return np.array(out)


def harmonised(d: pd.DataFrame) -> np.ndarray:
    return _convert(d, 1)


def released(d: pd.DataFrame) -> np.ndarray:
    return _convert(d, 0)


def evaluate_config(config: str) -> tuple[list[dict], dict]:
    """Return metric rows + per-unit AlphaGenome scores (for paired bootstrap / cross-width agreement)."""
    row1, _, abell_sig, row3, _ = m22.build_rows()
    curves = m23.load_all_curves()
    rows = []
    units = {}
    models = common.MODEL_ORDER if config == "paper_16kb" else ["alphagenome"]
    for model in models:
        d = row3[model]
        rows.append(dict(config=config, dataset="siraj", task="T2", metric="spearman_rho",
                         population="official non-additive pairs (Table 1 / Fig. 3)",
                         model=model, value=rho(released(d), d["prediction"]), n=len(d)))
        rows.append(dict(config=config, dataset="siraj", task="T2", metric="spearman_rho", population=POP_SIRAJ_T2_REFALT,
                         model=model, value=rho(harmonised(d), d["prediction"]), n=len(d)))
        d = row1[model]
        rows.append(dict(config=config, dataset="abell", task="T2", metric="spearman_rho",
                         population="all canonical pairs (Fig. 3)",
                         model=model, value=rho(d["I_exp_fallback"], d["prediction"]), n=len(d)))
        rows.append(dict(config=config, dataset="abell", task="T2", metric="spearman_rho",
                         population="19 official non-additive pairs (Fig. 3)", model=model,
                         value=rho(abell_sig["I_exp_fallback"], abell_sig[f"I_{model}"]), n=len(abell_sig)))
        for dataset in ["siraj", "abell"]:
            c = curves[(dataset, "zero_shot")][model]
            for metric in ["auroc", "ap"]:
                rows.append(dict(config=config, dataset=dataset, task="T3", metric=metric,
                                 population=f"canonical pair pool, prevalence={c['baseline']:.3f} (Table 1 / Fig. 4)",
                                 model=model, value=float(c[metric]), n=int(c["n"])))
    if config == "paper_16kb":
        for dataset in ["siraj", "abell"]:
            for metric in ["auroc", "ap"]:
                c = curves[(dataset, "zero_shot")][m23.DISTANCE_KEY]
                rows.append(dict(config=config, dataset=dataset, task="T3", metric=metric,
                                 population="canonical pair pool", model="distance", value=float(c[metric]), n=int(c["n"])))
        src = row3[common.MODEL_ORDER[0]]
        rows.append(dict(config=config, dataset="siraj", task="T2", metric="spearman_rho",
                         population="official non-additive pairs (Table 1 / Fig. 3)", model="distance",
                         value=rho(released(src), m22.distance_score(src["variant1"], src["variant2"])), n=len(src)))
        rows.append(dict(config=config, dataset="siraj", task="T2", metric="spearman_rho", population=POP_SIRAJ_T2_REFALT,
                         model="distance", value=rho(harmonised(src), m22.distance_score(src["variant1"], src["variant2"])),
                         n=len(src)))

    # Per-unit AlphaGenome scores for bootstrap and cross-width agreement.
    t2 = row3["alphagenome"][["variant1", "variant2", "I_exp_fallback", "prediction"]].copy()
    units["siraj_T2"] = t2.assign(I_exp_fallback=released(t2))
    units["siraj_T2refalt"] = t2.assign(I_exp_fallback=harmonised(t2))
    units["abell_T2"] = row1["alphagenome"][["variant1", "variant2", "I_exp_fallback", "prediction"]].copy()
    for dataset in ["siraj", "abell"]:
        zs = m23.load_zeroshot_all_models(dataset)
        zs["pkey"] = [m23.pkey(a, b) for a, b in zip(zs["variant1"], zs["variant2"])]
        keys = m23.pair_keys(dataset)
        if dataset == "siraj":
            rk = m23.pair_row_keys(dataset)
            zs = zs[[(k, ct) in rk for k, ct in zip(zs["pkey"], zs["cell_type"])]]
        else:
            zs = zs[zs["pkey"].isin(keys)]
        zs["abs_ag"] = zs["I_alphagenome"].abs()
        units[f"{dataset}_T3"] = zs.groupby("pkey", as_index=False).agg(
            label=("label_epistatic", "max"), score=("abs_ag", "max"))
    return rows, units


def t1_on_pair_variants(config: str, dataset: str) -> list[dict]:
    """Supplementary: marginal (single-variant) effects from the same 4-haplotype runs."""
    src = CURRENT.get(dataset) or (ORIG_PAIR_ROOT / dataset / "alphagenome")
    cols = ["chrom", "pos1", "ref1", "alt1", "pos2", "ref2", "alt2", "cell_type", "output_type",
            "target_description", "pred_delta1", "pred_delta2"]
    df = pd.read_csv(src / "raw_all_scored_tracks_pair_long.tsv.gz", sep="\t", usecols=cols, low_memory=False)
    df["modality"] = primary.classify_modality(df)
    df = df[df["modality"].isin(["accessibility", "histone"])]
    parts = []
    for k in ["1", "2"]:
        p = df[["chrom", f"pos{k}", f"ref{k}", f"alt{k}", "cell_type", "modality", f"pred_delta{k}"]].copy()
        p["variant_key"] = (p["chrom"].astype(str) + ":" + p[f"pos{k}"].astype(str) + ":"
                            + p[f"ref{k}"].astype(str) + ":" + p[f"alt{k}"].astype(str))
        parts.append(p[["variant_key", "cell_type", "modality"]].assign(delta=p[f"pred_delta{k}"]))
    long = normalize_cell_type_column(pd.concat(parts, ignore_index=True))
    if dataset == "abell":
        long["cell_type"] = "GM12878"
    # Mean over tracks within modality and over every pair window the variant appears in.
    mod = long.groupby(["variant_key", "cell_type", "modality"])["delta"].mean().unstack("modality")
    mod = mod.dropna(subset=["accessibility", "histone"])
    score = ((mod["accessibility"] + mod["histone"]) / 2.0).rename("pred").reset_index()
    sv = load_sv_set(dataset).merge(score, on=["variant_key", "cell_type"], how="inner")
    out = []
    for pop, d in [("all pair variants in SV set", sv), ("significant (emVar) subset", sv[sv["is_sig"]])]:
        out.append(dict(config=config, dataset=dataset, task="T1_pair_variants(supplementary)", metric="spearman_rho",
                        population=pop, model="alphagenome", value=rho(d["experimental_effect"], d["pred"]), n=len(d)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", nargs="+", default=list(WIDTH_BP))
    ap.add_argument("--skip_t1", action="store_true")
    args = ap.parse_args()
    out_dir = SWEEP / "results"
    out_dir.mkdir(exist_ok=True)

    # 1) Paper configuration: must reproduce Table 1 exactly.
    CURRENT.update(abell=None, siraj=None)
    rows, base_units = evaluate_config("paper_16kb")
    t1 = pd.read_csv(TABLES / "table1_siraj.tsv", sep="\t").set_index("metric")
    ag = [r for r in rows if r["dataset"] == "siraj" and r["model"] == "alphagenome"]
    got = {(r["task"], r["metric"]): r["value"] for r in ag if r["task"] == "T3"}
    t2 = {("refalt" if r["population"] == POP_SIRAJ_T2_REFALT else "released"): r["value"]
          for r in ag if r["task"] == "T2"}
    for (task, metric), table_metric in [(("T3", "auroc"), "T3 AUROC"), (("T3", "ap"), "T3 AP")]:
        expected = t1.loc[table_metric, "zero_shot:alphagenome"]
        if not np.isclose(got[(task, metric)], expected, atol=1e-12):
            raise AssertionError(f"paper_16kb {table_metric}: got {got[(task, metric)]}, Table 1 has {expected}")
    # The current Table 1 T2 uses the ref/alt target (earlier versions used Siraj's released target).
    expected = t1.loc["T2 interaction rho", "zero_shot:alphagenome"]
    which = [k for k, v in t2.items() if np.isclose(v, expected, atol=1e-12)]
    if not which:
        raise AssertionError(f"paper_16kb T2: released {t2['released']}, ref/alt {t2['refalt']}; Table 1 has {expected}")
    print(f"paper_16kb reproduces Table 1 AlphaGenome zero-shot T3 and T2 ({which[0]} target) exactly")
    if not args.skip_t1:
        for ds in ["siraj", "abell"]:
            rows += t1_on_pair_variants("paper_16kb", ds)

    # 2) Each context width from this sweep.
    units_by_width = {}
    for width in args.widths:
        if not all((ag_dir(ds, width) / "pair_summary.tsv").exists() for ds in ["abell", "siraj"]):
            print(f"skip {width}: merged outputs not found")
            continue
        CURRENT.update(abell=ag_dir("abell", width), siraj=ag_dir("siraj", width))
        r, u = evaluate_config(width)
        units_by_width[width] = u
        rows += r
        if not args.skip_t1:
            for ds in ["siraj", "abell"]:
                rows += t1_on_pair_variants(width, ds)
        print(f"evaluated {width}")
    CURRENT.update(abell=None, siraj=None)

    metrics = pd.DataFrame(rows)
    metrics["context_bp"] = metrics["config"].map(lambda c: WIDTH_BP.get(c, WIDTH_BP["16kb"]))
    metrics.to_csv(out_dir / "context_sweep_metrics.tsv", sep="\t", index=False)

    # 3) Paired bootstrap vs the 16 kb rerun + agreement of predictions with 16 kb.
    rng = np.random.default_rng(SEED)
    ref = units_by_width.get("16kb")
    deltas, agree = [], []
    if ref is not None:
        for width, u in units_by_width.items():
            for key in ["siraj_T2", "siraj_T2refalt", "abell_T2"]:
                a, b = ref[key], u[key]
                if not (a[["variant1", "variant2"]].values == b[["variant1", "variant2"]].values).all():
                    raise AssertionError(f"{key}: row order differs between 16kb and {width}")
                y = a["I_exp_fallback"].to_numpy(float)
                pa, pb = a["prediction"].to_numpy(float), b["prediction"].to_numpy(float)
                idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
                vb = np.array([rho(y[i], pb[i]) for i in idx])
                diff = vb - np.array([rho(y[i], pa[i]) for i in idx])
                deltas.append(dict(dataset=key.split("_")[0],
                                   task="T2 spearman_rho" + (" (sign-harmonised)" if key.endswith("refalt") else ""), width=width,
                                   value=rho(y, pb), value_ci_low=np.percentile(vb, 2.5),
                                   value_ci_high=np.percentile(vb, 97.5),
                                   delta_vs_16kb=rho(y, pb) - rho(y, pa),
                                   ci_low=np.percentile(diff, 2.5), ci_high=np.percentile(diff, 97.5), n=len(y)))
                agree.append(dict(dataset=key.split("_")[0], population=key, width=width,
                                  spearman_vs_16kb_prediction=rho(pa, pb),
                                  median_abs_pred_ratio_vs_16kb=float(np.median(np.abs(pb)) / np.median(np.abs(pa)))))
            for key in ["siraj_T3", "abell_T3"]:
                from sklearn.metrics import roc_auc_score

                a, b = ref[key].set_index("pkey"), u[key].set_index("pkey").loc[ref[key]["pkey"]]
                y = a["label"].to_numpy(bool)
                sa, sb = a["score"].to_numpy(float), b["score"].to_numpy(float)
                diff, vb = [], []
                while len(diff) < N_BOOT:
                    i = rng.integers(0, len(y), size=len(y))
                    if y[i].min() == y[i].max():
                        continue
                    vb.append(roc_auc_score(y[i], sb[i]))
                    diff.append(vb[-1] - roc_auc_score(y[i], sa[i]))
                deltas.append(dict(dataset=key.split("_")[0], task="T3 auroc", width=width,
                                   value=roc_auc_score(y, sb), value_ci_low=np.percentile(vb, 2.5),
                                   value_ci_high=np.percentile(vb, 97.5),
                                   delta_vs_16kb=roc_auc_score(y, sb) - roc_auc_score(y, sa),
                                   ci_low=np.percentile(diff, 2.5), ci_high=np.percentile(diff, 97.5), n=len(y)))
                agree.append(dict(dataset=key.split("_")[0], population=key, width=width,
                                  spearman_vs_16kb_prediction=rho(sa, sb),
                                  median_abs_pred_ratio_vs_16kb=float(np.median(sb) / np.median(sa))))
        pd.DataFrame(deltas).to_csv(out_dir / "context_sweep_delta_vs_16kb_bootstrap.tsv", sep="\t", index=False)
        pd.DataFrame(agree).to_csv(out_dir / "context_sweep_prediction_agreement_vs_16kb.tsv", sep="\t", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60):
        ag = metrics[metrics["model"] == "alphagenome"]
        print(ag.pivot_table(index=["dataset", "task", "metric", "population"], columns="config", values="value",
                             sort=False).round(3).to_string())
        if deltas:
            print(pd.DataFrame(deltas).round(3).to_string(index=False))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
