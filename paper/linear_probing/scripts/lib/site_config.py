"""Site-specific paths, in ONE place, overridable by environment variable.

Each value is resolved in this order:

    1. the environment variable named below
    2. a file shipped inside this package, where one exists (pair tables)
    3. a default derived from PROBING_SOURCE_DATA

Nothing in this module reads the network or guesses. If a required path is missing, the calling
script fails with a message naming the exact variable to set -- never a stack trace 40 lines deep in
pyfaidx, and never a silent fallback to something that happens to exist.

    export PROBING_REF_FASTA=/path/to/hg38.fa            # required for any extraction
    export PROBING_NT_CHECKPOINT=/path/to/nt-snapshot     # required for NT extraction
    export PROBING_EVO2_CHECKPOINT=/path/to/evo2_7b.pt    # required for Evo2 extraction
    export PROBING_SOURCE_DATA=/path/to/source_data      # only if not using the bundled tables

Reference genome: GRCh38/hg38 with chr-prefixed contigs, matching the `variant_id` convention in the
frozen labels (e.g. `chr10:98266059:G:A`). GRCh38.p14 is fine; the labels were built against hg38 and
every variant carries an explicit REF that extraction verifies base-by-base before embedding, so a
mismatched build fails loudly at the first variant rather than producing quietly wrong sequences.
"""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]

# Defaults under the source-data tree. If they do not exist, the missing path is reported, not
# silently substituted.
# No source tree unless PROBING_SOURCE_DATA is set.
_DEFAULT_SOURCE = Path(os.environ["PROBING_SOURCE_DATA"]) if os.environ.get("PROBING_SOURCE_DATA") else None
_DEFAULT_NT = (_DEFAULT_SOURCE / "cache/huggingface/hub/models--InstaDeepAI--nucleotide-transformer-"
                                 "v2-500m-multi-species/snapshots/"
                                 "06615c1660c892fc199840c18123f8385b3542a8") if _DEFAULT_SOURCE else None
_DEFAULT_EVO2 = (_DEFAULT_SOURCE / "envs/hf_cache/evo2_7b/evo2_7b.pt") if _DEFAULT_SOURCE else None


def _env(name: str, default: Path | None) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else default


def source_data_root() -> Path | None:
    return _env("PROBING_SOURCE_DATA", _DEFAULT_SOURCE if _DEFAULT_SOURCE and _DEFAULT_SOURCE.exists() else None)


def reference_fasta(required: bool = True) -> Path:
    path = _env("PROBING_REF_FASTA", None)
    if path is None:
        root = source_data_root()
        if root is not None:
            path = root / "data/reference/hg38.fa"
    if required and (path is None or not path.exists()):
        raise SystemExit(
            "Reference FASTA not found.\n"
            "  export PROBING_REF_FASTA=/path/to/hg38.fa\n"
            "  (GRCh38/hg38, chr-prefixed contigs, with a .fai alongside it)\n"
            f"  tried: {path}")
    return path


def nt_checkpoint(required: bool = True) -> Path:
    path = _env("PROBING_NT_CHECKPOINT", _DEFAULT_NT)
    if required and (path is None or not path.exists()):
        raise SystemExit(
            "NT checkpoint not found.\n"
            "  export PROBING_NT_CHECKPOINT=/path/to/snapshot\n"
            "  Pinned revision 06615c1660c892fc199840c18123f8385b3542a8 of\n"
            "  InstaDeepAI/nucleotide-transformer-v2-500m-multi-species.\n"
            "  The directory must contain config.json, model.safetensors, modeling_esm.py,\n"
            "  esm_config.py, tokenizer_config.json, vocab.txt -- the custom modelling files are\n"
            "  why trust_remote_code=True is used, and they must be the LOCAL pinned copies.\n"
            f"  tried: {path}")
    return path


def evo2_checkpoint(required: bool = True) -> Path:
    path = _env("PROBING_EVO2_CHECKPOINT", _DEFAULT_EVO2)
    if required and (path is None or not path.exists()):
        raise SystemExit(
            "Evo2 checkpoint not found.\n"
            "  export PROBING_EVO2_CHECKPOINT=/path/to/evo2_7b.pt\n"
            "  A merged single-file checkpoint for arcinstitute/evo2_7b. If you only have the\n"
            "  HuggingFace shards, let the evo2 package merge them once and point at the result.\n"
            f"  tried: {path}")
    return path


def pair_table(dataset: str) -> Path:
    """Pair tables are BUNDLED with this package, so no external path is needed for pair work."""
    bundled = PACKAGE_ROOT / "source_tables" / f"{dataset}_pair_level_table.tsv"
    if bundled.exists():
        return bundled
    root = source_data_root()
    if root is not None:
        legacy = {
            "siraj": root / ("pair_level_prediction/input_files/"
                             "siraj_pair_level_table.with_official_haplos_ints.tsv"),
            "abell": root / "data/abell_pair_level_table.hg38.tsv",
        }.get(dataset)
        if legacy and legacy.exists():
            return legacy
    raise SystemExit(
        f"pair table for '{dataset}' not found.\n"
        f"  expected bundled at {bundled}\n"
        f"  or set PROBING_SOURCE_DATA to a source-data tree containing the originals.")
