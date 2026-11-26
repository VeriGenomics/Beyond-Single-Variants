#!/usr/bin/env python3
"""Apply the pre-specified model-selection rule (README) and assemble Tables B-E.

Rule per Siraj representation (GLS): candidate (scope, link) is defensible if improvement CI lower bound > 0 and the point
estimate exceeds the max improvement of that link in the additive-null simulations. Simplest defensible wins
(shared < percell; sigmoid < ispline); otherwise linear. Forced-correction sensitivity models: shared sigmoid and shared ispline.
Writes results/selected_model.json and tables/table{B,C,D,E}_*.tsv (+ .md)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from lib_io import RES, TAB


def md(df, path, floatfmt=3):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    open(path, "w").write("\n".join(lines) + "\n")


def select():
    m = pd.read_csv(RES / "cv_eval" / "metrics.tsv", sep="\t")
    sims = pd.read_csv(RES / "sims" / "sim_summary.tsv", sep="\t", keep_default_na=False, na_values=[""])
    nsim = sims[(sims["scenario"] == "null") & (sims["estimator"] == "main")]
    null = nsim.groupby("link")["improvement"].agg(["max", "mean"])
    nullp = nsim.groupby("link")["improvement_profile"].agg(["max", "mean"])
    sel, audit = {}, []
    for table in ["siraj_anchored", "siraj_log2fc", "abell_anchored", "abell_anchored_sumcoded"]:
        chosen = None
        for scope in ["shared", "percell"]:
            for link in ["sigmoid", "ispline"]:
                r = m[(m["table"] == table) & (m["weighting"] == "gls") & (m["scope"] == scope) & (m["link"] == link)]
                if not len(r):
                    continue
                r = r.iloc[0]
                nmax = float(null.loc[link, "max"]) if link in null.index else np.nan
                pmax = float(nullp.loc[link, "max"]) if link in nullp.index else np.nan
                ok_inv = bool(r["improvement_lo"] > 0 and r["improvement"] > nmax)
                ok_prof = bool(r.get("improvement_profile_lo", np.nan) > 0 and r.get("improvement_profile", np.nan) > pmax)
                ok = ok_inv or ok_prof
                audit.append({"table": table, "scope": scope, "link": link,
                              "inv_improvement": r["improvement"], "inv_ci_lo": r["improvement_lo"], "inv_ci_hi": r["improvement_hi"],
                              "inv_null_sim_max": nmax, "inv_defensible": ok_inv,
                              "prof_improvement": r.get("improvement_profile"), "prof_ci_lo": r.get("improvement_profile_lo"),
                              "prof_ci_hi": r.get("improvement_profile_hi"), "prof_null_sim_max": pmax, "prof_defensible": ok_prof,
                              "defensible": ok})
                if ok and chosen is None:
                    chosen = {"scope": scope, "link": link}
        sel[table] = chosen or {"scope": "shared", "link": "linear"}
        sel[table]["selected_by_rule"] = chosen is not None
    # model used for decomposition / benchmark sensitivity when the rule selects linear: forced shared sigmoid
    for t in list(sel):
        sel[t + "__forced"] = {"scope": "shared", "link": "sigmoid"} if sel[t]["link"] == "linear" else dict(sel[t])
    a = pd.DataFrame(audit)
    a.to_csv(TAB / "model_selection_audit.tsv", sep="\t", index=False)
    md(a, TAB / "model_selection_audit.md", 4)
    json.dump(sel, open(RES / "selected_model.json", "w"), indent=1)
    print(a.round(4).to_string(index=False))
    print(json.dumps(sel, indent=1))
    return sel


def tables(sel):
    m = pd.read_csv(RES / "cv_eval" / "metrics.tsv", sep="\t")
    bc = pd.read_csv(RES / "cv_eval" / "by_cell.tsv", sep="\t")
    # Table B
    cols = ["table", "weighting", "scope", "link", "n", "mse_add", "mse_global", "improvement", "improvement_lo", "improvement_hi",
            "improvement_precw", "r2cv_eps", "frac_units_clipped", "improvement_profile", "improvement_profile_lo",
            "improvement_profile_hi", "r2_profile_decomp", "pearson_raw_global_prof"]
    tb = m[[c for c in cols if c in m.columns]].sort_values(["table", "weighting", "scope", "link"])
    tb.to_csv(TAB / "tableB_global_model_comparison.tsv", sep="\t", index=False)
    md(tb, TAB / "tableB_global_model_comparison.md", 4)
    bcc = bc[bc["weighting"] == "gls"][["table", "scope", "link", "cell_type", "n", "mse_add", "mse_global", "improvement", "improvement_lo", "improvement_hi"]]
    bcc.to_csv(TAB / "tableB2_by_cell_type.tsv", sep="\t", index=False)
    md(bcc, TAB / "tableB2_by_cell_type.md", 4)
    # Table C
    rows = []
    for table in ["siraj_anchored", "siraj_log2fc", "abell_anchored"]:
        for key in [table, table + "__forced"]:
            s = sel[key]
            r = m[(m["table"] == table) & (m["weighting"] == "gls") & (m["scope"] == s["scope"]) & (m["link"] == s["link"])]
            if not len(r):
                continue
            r = r.iloc[0]
            rec = {"table": table, "model": f"{s['scope']} {s['link']}", "role": "selected" if key == table else "forced sensitivity",
                   "n": r["n"], "sd_eps_raw": r["sd_eps_raw"], "sd_eps_global": r["sd_eps_global"], "sd_eps_residual": r["sd_eps_residual"],
                   "r2cv_eps": r["r2cv_eps"], "r2cv_lo": r["r2cv_lo"], "r2cv_hi": r["r2cv_hi"], "pearson_raw_global": r["pearson_raw_global"],
                   "frac_raw_gt2se": r["frac_abs_raw_gt_2se"], "frac_residual_gt2se": r["frac_abs_residual_gt_2se"],
                   "t2_mean_abs_raw": r.get("t2_mean_abs_raw"), "t2_mean_abs_residual": r.get("t2_mean_abs_residual"),
                   "t2_sign_concordance": r.get("t2_sign_concordance_raw_vs_residual")}
            sf = RES / "significance" / f"summary_{table}_{s['scope']}_{s['link']}.tsv"
            if sf.exists():
                ss = pd.read_csv(sf, sep="\t").set_index("labels")
                rec |= {"official_pos_units": ss.loc["raw", "n_official_units"], "matched_raw_pos": ss.loc["raw", "n_pos_units"],
                        "residual_pos": ss.loc["residual", "n_pos_units"], "retained_vs_raw": ss.loc["residual", "retained_vs_raw_matched"],
                        "lost_vs_raw": ss.loc["residual", "lost_vs_raw_matched"], "new_vs_raw": ss.loc["residual", "new_vs_raw_matched"],
                        "jaccard_residual_vs_raw": ss.loc["residual", "jaccard_vs_raw_matched"],
                        "t3_pos_pairs_raw": ss.loc["raw", "t3_pos_pairs"] if "t3_pos_pairs" in ss else np.nan,
                        "t3_pos_pairs_residual": ss.loc["residual", "t3_pos_pairs"] if "t3_pos_pairs" in ss else np.nan}
            rows.append(rec)
    tc = pd.DataFrame(rows)
    tc.to_csv(TAB / "tableC_residual_epistasis.tsv", sep="\t", index=False)
    md(tc, TAB / "tableC_residual_epistasis.md", 3)
    # Table D
    p2 = RES / "benchmark" / "t2_summary.tsv"
    if p2.exists():
        t2 = pd.read_csv(p2, sep="\t")
        keep = []
        for table in ["siraj_anchored", "siraj_log2fc"]:
            for key in {table, table + "__forced"}:
                s = sel[key]
                keep.append(t2[(t2["table"] == table) & (t2["scope"] == s["scope"]) & (t2["link"] == s["link"])])
        td = pd.concat(keep).drop_duplicates()[["table", "scope", "link", "readout", "model", "n", "rho_raw", "rho_raw_lo", "rho_raw_hi",
                                                "rho_residual", "rho_residual_lo", "rho_residual_hi", "diff_residual_minus_raw",
                                                "diff_residual_lo", "diff_residual_hi", "rho_latent", "rho_latent_lo", "rho_latent_hi"]]
        td.to_csv(TAB / "tableD_benchmark_T2.tsv", sep="\t", index=False)
        md(td, TAB / "tableD_benchmark_T2.md", 3)
    p3 = RES / "benchmark" / "t3_summary.tsv"
    if p3.exists():
        t3 = pd.read_csv(p3, sep="\t")
        t3.to_csv(TAB / "tableD_benchmark_T3.tsv", sep="\t", index=False)
        md(t3, TAB / "tableD_benchmark_T3.md", 3)
    # Table E: anchored vs log2fc
    oof = pd.read_csv(RES / "cv_eval" / "oof_units.tsv.gz", sep="\t", low_memory=False)
    rows = []
    for scope, link in [("shared", "sigmoid"), ("shared", "ispline"), ("percell", "sigmoid"), ("percell", "ispline")]:
        a = oof[(oof["table"] == "siraj_anchored") & (oof["weighting"] == "gls") & (oof["scope"] == scope) & (oof["link"] == link)]
        f = oof[(oof["table"] == "siraj_log2fc") & (oof["weighting"] == "gls") & (oof["scope"] == scope) & (oof["link"] == link)]
        j = a.merge(f, on="unit_id", suffixes=("_a", "_f"))
        if not len(j):
            continue
        t2 = j["is_t2_a"].fillna(False).astype(bool)
        ma = m[(m["table"] == "siraj_anchored") & (m["weighting"] == "gls") & (m["scope"] == scope) & (m["link"] == link)].iloc[0]
        mf = m[(m["table"] == "siraj_log2fc") & (m["weighting"] == "gls") & (m["scope"] == scope) & (m["link"] == link)].iloc[0]
        rec = {"scope": scope, "link": link, "n": len(j),
               "improvement_anchored": ma["improvement"], "improvement_log2fc": mf["improvement"],
               "r2cv_anchored": ma["r2cv_eps"], "r2cv_log2fc": mf["r2cv_eps"]}
        for c in ["eps_raw", "eps_global", "eps_residual", "eps_latent"]:
            rec[f"pearson_{c}"] = np.corrcoef(j[f"{c}_a"], j[f"{c}_f"])[0, 1] if j[f"{c}_a"].std() > 0 else np.nan
            rec[f"pearson_{c}_T2"] = np.corrcoef(j.loc[t2, f"{c}_a"], j.loc[t2, f"{c}_f"])[0, 1] if j.loc[t2, f"{c}_a"].std() > 0 else np.nan
        for ct, g in j.groupby("cell_type_a"):
            rec[f"pearson_eps_global_{ct}"] = np.corrcoef(g["eps_global_a"], g["eps_global_f"])[0, 1] if g["eps_global_a"].std() > 0 else np.nan
        rows.append(rec)
    te = pd.DataFrame(rows)
    p2 = RES / "benchmark" / "t2_summary.tsv"
    if p2.exists():
        t2s = pd.read_csv(p2, sep="\t")
        for i, r in te.iterrows():
            for table, tag in [("siraj_anchored", "anchored"), ("siraj_log2fc", "log2fc")]:
                s = t2s[(t2s["table"] == table) & (t2s["scope"] == r["scope"]) & (t2s["link"] == r["link"]) & (t2s["model"] != "distance")]
                te.loc[i, f"mean_T2_rho_raw_{tag}"] = s["rho_raw"].mean()
                te.loc[i, f"mean_T2_rho_residual_{tag}"] = s["rho_residual"].mean()
    te.to_csv(TAB / "tableE_estimator_sensitivity.tsv", sep="\t", index=False)
    md(te, TAB / "tableE_estimator_sensitivity.md", 3)


if __name__ == "__main__":
    import sys
    sel = select() if (len(sys.argv) < 2 or sys.argv[1] != "tables") else json.load(open(RES / "selected_model.json"))
    if len(sys.argv) < 2 or sys.argv[1] in ("tables", "all"):
        tables(sel)
