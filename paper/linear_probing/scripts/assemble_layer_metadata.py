#!/usr/bin/env python3
"""Assemble per-shard metadata into the single_variant_metadata.tsv.gz each layer directory needs.

Extraction writes one metadata file per shard, carrying only what it knows: variant identity, the
frozen group/fold, and the (file, row) address. The probe additionally needs `experimental_effect`
and `cell_type_if_relevant`, which come from the frozen labels. This script joins them.

THE CELL-TYPE EXPANSION, AND WHY IT IS CORRECT
    A frozen sequence representation does not depend on cell type, so Siraj is embedded ONCE per
    variant. But the probe fits a separate ridge per cell type, so it needs one row per
    (variant, cell type) -- five rows pointing at the SAME embedding row. Cell-type specificity
    enters through the probe, never through the representation; duplicating the address is the
    point, not a bug.

    This is why `validate_embedding_format.py` checks address uniqueness per
    (file, row, cell_type) rather than per (file, row): the latter is right for a writer bug and
    wrong for a legitimate multi-cell-type dataset.

REPLICATE COLLAPSE  (a shared-protocol decision, not a local convenience)
    Some variants are assayed more than once within one cell type, under different constructs:
    8,819 such rows in Kircher (4,021 variants, every one of them spanning >1 regulatory element --
    e.g. SORT1-flip vs SORT1.2) and 792 in Abell (multiple varID constructs). Siraj has none.

    Those rows carry DIFFERENT measured effects but an IDENTICAL model input, because extraction
    embeds the genomic context, not the specific assay construct. From the probe's point of view
    they are duplicate x with disagreeing y, and no representation can tell them apart.

    They are therefore collapsed to one row per (variant, cell type) by taking the MEAN effect.
    Keeping them separate would silently give multi-construct variants extra weight in the ridge
    loss purely because the assay tested them twice -- the same uneven-pooling problem the protocol
    already forbids for Siraj's variant x cell-type rows. The count collapsed is reported per layer
    directory so the decision is visible rather than implicit.

    Limitation worth stating plainly: this discards real experimental signal about construct
    context. It is the honest choice given a representation that cannot encode which construct was
    assayed, not the best imaginable use of the Kircher data.

Rows are emitted in shard order, and only for variants that were actually embedded -- a variant
skipped during extraction (e.g. an N-containing context NT cannot tokenise) simply has no row.
Coverage is reported, never silently patched.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

from io_utils import atomic_tsv  # noqa: E402
from path_safety import PROJECT_ROOT  # noqa: E402

SINGLE_COLUMNS = [
    "variant_id", "cell_type_if_relevant", "group_id", "fold", "ref", "alt",
    "experimental_effect", "qc_pass", "embedding_file", "embedding_row",
]


def assemble(layer_dir: Path, labels: pd.DataFrame, multi_cell: bool) -> dict:
    shards = sorted(glob.glob(str(layer_dir / "delta_z.shard-*.meta.tsv.gz")))
    if not shards:
        return {"layer_dir": str(layer_dir), "status": "NO_SHARDS", "rows": 0}
    meta = pd.concat([pd.read_csv(s, sep="\t", low_memory=False) for s in shards],
                     ignore_index=True)
    meta = meta.drop(columns=["cell_type_if_relevant", "experimental_effect"])

    # ONE ROW PER (variant, cell type), always -- see REPLICATE COLLAPSE in the module docstring.
    agg = (labels.groupby(["variant_id", "cell_type"], as_index=False)
           .agg(experimental_effect=("experimental_effect", "mean"),
                n_source_measurements=("experimental_effect", "size")))
    collapsed = int((agg.n_source_measurements > 1).sum())
    joined = meta.merge(agg.drop(columns="n_source_measurements"), on="variant_id", how="inner")
    joined = joined.rename(columns={"cell_type": "cell_type_if_relevant"})

    joined = joined[SINGLE_COLUMNS].sort_values(
        ["variant_id", "cell_type_if_relevant"]).reset_index(drop=True)
    atomic_tsv(joined, layer_dir / "single_variant_metadata.tsv.gz")

    skips = sorted(glob.glob(str(layer_dir / "delta_z.shard-*.skipped.tsv")))
    n_skipped = sum(len(pd.read_csv(s, sep="\t")) for s in skips) if skips else 0
    return {
        "layer_dir": str(layer_dir.relative_to(PROJECT_ROOT)),
        "status": "OK",
        "shards": len(shards),
        "embedded_variants": int(meta.variant_id.nunique()),
        "rows": int(len(joined)),
        "cell_types": int(joined.cell_type_if_relevant.nunique()),
        "skipped_variants": n_skipped,
        "collapsed_replicate_groups": collapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    args = parser.parse_args()

    root = Path(args.root).resolve()
    # The labels PATH comes from PROBING_PROTOCOL.yaml, never from the dataset name. This is where
    # qc_pass actually enters the pipeline -- run_linear_probe.py reads qc_pass from the metadata
    # this script writes, not from its own --labels argument -- so a hardcoded path here silently
    # pins the whole probe to a superseded label file (it did exactly that after the v1.0.2 Abell correction).
    import yaml
    _spec = yaml.safe_load((root / "PROBING_PROTOCOL.yaml").read_text())
    _entry = (_spec.get("labels") or {}).get(args.dataset)
    if not _entry or "file" not in _entry:
        raise SystemExit(f"PROBING_PROTOCOL.yaml has no labels.{args.dataset}.file entry; "
                         f"refusing to guess a label path")
    _labels_path = root / _entry["file"]
    if not _labels_path.exists():
        raise SystemExit(f"labels.{args.dataset}.file names {_entry['file']}, which does not exist")
    print(f"labels file (from PROBING_PROTOCOL.yaml): {_entry['file']}", flush=True)
    labels = pd.read_csv(_labels_path, sep="\t",
                         usecols=["variant_id", "cell_type", "experimental_effect", "qc_pass"],
                         low_memory=False)
    labels = labels.loc[labels.qc_pass & labels.experimental_effect.notna()]
    multi_cell = labels.cell_type.nunique() > 1

    base = root / f"embeddings/{args.model}/{args.dataset}/by_layer"
    if not base.exists():
        raise SystemExit(f"no by_layer directory: {base}")

    print(f"{args.model}/{args.dataset}: {labels.cell_type.nunique()} cell type(s), "
          f"{'expanding per cell type' if multi_cell else 'one row per variant'}", flush=True)
    for layer_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        report = assemble(layer_dir, labels, multi_cell)
        print(f"  {layer_dir.name:24} {report.get('status'):9} "
              f"shards={report.get('shards', 0):>4} variants={report.get('embedded_variants', 0):>7} "
              f"rows={report.get('rows', 0):>8} skipped={report.get('skipped_variants', 0)}",
              flush=True)


if __name__ == "__main__":
    main()
