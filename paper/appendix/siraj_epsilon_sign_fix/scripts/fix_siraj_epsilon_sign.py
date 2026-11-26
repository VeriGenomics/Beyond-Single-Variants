#!/usr/bin/env python3
"""Apply the Siraj released-epsilon sign harmonisation to every file in this share folder that
carries the Siraj measured pairwise epsilon, and recompute metrics derived from it.

Idempotent: a file that already has <col>_siraj_released is skipped. Every file is copied to
ARCHIVE (outside the upload folder) before it is replaced; replacement writes a new file and renames
it, so hard links (e.g. into prediction_tables_full) keep the original content.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(_os.environ.get("PROJECT_ROOT", "."))
_PT = _Path(_os.environ.get("PREDICTION_TABLES", str(_PROJECT_ROOT / "prediction_tables")))
_PAPER = next(p for p in _Path(__file__).resolve().parents if (p / "linear_probing").is_dir())  # repo paper/


import gzip
import io
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from siraj_sign import FIX, GT, HAPLOS_INTS, ROOT, SIGN_TABLE, build_sign_table, harmonise_frame, sign_maps  # noqa: E402

ARCHIVE = Path(str(_PROJECT_ROOT / "archive/prediction_tables_pre_siraj_sign_fix"))
HAPLOS_SRC = Path(str(_PROJECT_ROOT / "siraj_epsilon_audit/data_preprocess_haplos/data/preprocess/haplos/haplos_ints.txt.gz"))
MEASURED = ["mpra_epsilon", "siraj_mpra_epsilon", "epsilon_exp"]
ZS = ROOT / "pair_haplotype" / "zero_shot" / "siraj"
LP = ROOT / "pair_haplotype" / "linear_probing" / "siraj"
SW = ROOT / "context_length_sweep" / "predictions" / "siraj"

FILES = [(GT.relative_to(ROOT), "variant_cell")]
for m in ["enformer", "borzoi", "alphagenome"]:
    FILES += [((ZS / m / "pair_summary.tsv").relative_to(ROOT), "pair_row_id"),
              ((ZS / m / "raw_all_scored_tracks_pair_long.tsv.gz").relative_to(ROOT), "pair_row_id"),
              ((LP / m / "prediction_pair_row_level.tsv.gz").relative_to(ROOT), "variant_cell"),
              ((LP / m / "prediction_pair_unique.tsv.gz").relative_to(ROOT), "variant_pair")]
FILES += [((ZS / "nt" / "prediction_pair_row_level.tsv.gz").relative_to(ROOT), "variant_cell")]
for m in ["nt", "evo2"]:
    FILES += [((LP / m / "prediction_pair_unique.tsv.gz").relative_to(ROOT), "hashed_pair_id")]
for w in sorted(p.name for p in SW.iterdir() if (p / "merged" / "pair_summary.tsv").exists()):
    FILES += [((SW / w / "merged" / "pair_summary.tsv").relative_to(ROOT), "pair_row_id"),
              ((SW / w / "merged" / "raw_all_scored_tracks_pair_long.tsv.gz").relative_to(ROOT), "pair_row_id")]


def header(path: Path) -> list[str]:
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as fh:
        return fh.readline().rstrip("\n").split("\t")


def backup(rel: Path) -> None:
    dst = ARCHIVE / rel
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)


def harmonise_file(rel: Path, key: str, maps: dict) -> dict:
    path = ROOT / rel
    cols_all = header(path)
    cols = [c for c in MEASURED if c in cols_all]
    if not cols:
        return {"file": str(rel), "status": "no measured column"}
    if any(f"{c}_siraj_released" in cols_all for c in cols):
        return {"file": str(rel), "status": "already harmonised (skipped)"}
    backup(rel)
    tmp = path.with_name(path.name + ".tmp_signfix")
    gz = path.suffix == ".gz"
    n = n_meas = n_flip = 0
    reader = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, chunksize=1_000_000)
    with (gzip.open(tmp, "wt", compresslevel=6) if gz else open(tmp, "w")) as fh:
        for i, chunk in enumerate(reader):
            out = harmonise_frame(chunk, cols, key, maps)
            out.to_csv(fh, sep="\t", index=False, header=(i == 0))
            n += len(out)
            n_meas += int((out["siraj_recode_sign"] != "").sum())
            n_flip += int((out["siraj_recode_sign"] == "-1").sum())
    os.replace(tmp, path)
    return {"file": str(rel), "status": "harmonised", "key": key, "columns": ",".join(cols), "rows": n,
            "rows_with_measured_eps": n_meas, "rows_sign_flipped": n_flip}


def recompute_lp_summaries() -> list[dict]:
    log = []
    for m in ["enformer", "borzoi", "alphagenome", "nt", "evo2"]:
        ps_path = LP / m / "pair_summary.tsv"
        ps = pd.read_csv(ps_path, sep="\t")
        if (ps["metric_block"] == "task2_continuous_siraj_released_sign").any():
            log.append({"file": str(ps_path.relative_to(ROOT)), "status": "already recomputed (skipped)"})
            continue
        u = pd.read_csv(LP / m / "prediction_pair_unique.tsv.gz", sep="\t")
        backup(ps_path.relative_to(ROOT))
        new_rows = []
        for idx, row in ps[ps["metric_block"] == "task2_continuous"].iterrows():
            d = u[u["layer"] == row["layer"]] if "layer" in u.columns else u
            d = d[d["epsilon_exp"].notna()]
            rho_rel = spearmanr(d["epsilon_pred"], d["epsilon_exp_siraj_released"])[0]
            r_rel = pearsonr(d["epsilon_pred"], d["epsilon_exp_siraj_released"])[0]
            if len(d) != int(row["n"]) or abs(rho_rel - row["spearman"]) > 1e-9 or abs(r_rel - row["pearson"]) > 1e-9:
                raise SystemExit(f"{m} {row['layer']}: cannot reproduce original task2 ({len(d)}, {rho_rel}, {r_rel}) vs "
                                 f"({row['n']}, {row['spearman']}, {row['pearson']})")
            old = row.copy()
            old["metric_block"] = "task2_continuous_siraj_released_sign"
            new_rows.append(old)
            ps.loc[idx, "spearman"] = spearmanr(d["epsilon_pred"], d["epsilon_exp"])[0]
            ps.loc[idx, "pearson"] = pearsonr(d["epsilon_pred"], d["epsilon_exp"])[0]
            log.append({"file": str(ps_path.relative_to(ROOT)), "status": "task2 recomputed", "layer": row["layer"], "n": len(d),
                        "spearman_released": rho_rel, "spearman_harmonised": ps.loc[idx, "spearman"],
                        "pearson_released": r_rel, "pearson_harmonised": ps.loc[idx, "pearson"]})
        ps = pd.concat([ps, pd.DataFrame(new_rows)], ignore_index=True)
        tmp = ps_path.with_name(ps_path.name + ".tmp_signfix")
        ps.to_csv(tmp, sep="\t", index=False)
        os.replace(tmp, ps_path)
    return log


def main() -> None:
    (FIX / "inputs").mkdir(parents=True, exist_ok=True)
    if not HAPLOS_INTS.exists():
        shutil.copy2(HAPLOS_SRC, HAPLOS_INTS)
    gt = pd.read_csv(GT, sep="\t", low_memory=False)
    st = build_sign_table(gt)
    st.to_csv(SIGN_TABLE, sep="\t", index=False)
    print(f"sign table: {len(st)} released rows; flipped (ar/ra lowest): {int((st['siraj_recode_sign'] < 0).sum())}")
    maps = sign_maps(st)
    log = [harmonise_file(rel, key, maps) for rel, key in FILES]
    for r in log:
        print(r)
    lp = recompute_lp_summaries()
    for r in lp:
        print(r)
    changed = [r for r in log + lp if r.get("status", "").startswith(("harmonised", "task2"))]
    if changed:  # keep the log of the run that actually changed files (verify_fix.py reads it)
        pd.DataFrame(log + lp).to_csv(FIX / "fix_log.tsv", sep="\t", index=False)

    # upload manifest: refresh sizes of modified files, add the fix folder's files
    man_path = ROOT / "MANIFEST.tsv"
    backup(Path("MANIFEST.tsv"))
    man = pd.read_csv(man_path, sep="\t", dtype=str, keep_default_na=False)
    touched = {r["file"] for r in log + lp if r.get("status", "").startswith(("harmonised", "task2"))}
    for i, rp in enumerate(man["relative_path"]):
        cand = rp.replace("zero_shot/zero_shot/", "zero_shot/")
        if cand in touched and (ROOT / cand).exists():
            man.loc[i, "file_size"] = str((ROOT / cand).stat().st_size)
    extra = []
    for p in sorted(FIX.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".tmp_signfix"):
            rel = str(p.relative_to(ROOT))
            if rel not in set(man["relative_path"]):
                extra.append({"relative_path": rel, "description": "Siraj epsilon sign harmonisation",
                              "file_size": str(p.stat().st_size), "recommended_upload": "YES", "reason": "provenance of the fix"})
    man = pd.concat([man, pd.DataFrame(extra)], ignore_index=True)
    man.to_csv(man_path, sep="\t", index=False)
    print(f"manifest: refreshed sizes, added {len(extra)} rows")


if __name__ == "__main__":
    main()
