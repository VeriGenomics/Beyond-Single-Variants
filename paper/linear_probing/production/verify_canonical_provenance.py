#!/usr/bin/env python3
"""Provenance gate: prove the LIVE package's executable shared scripts (run_linear_probe.py,
validate_embedding_format.py, scripts/lib/*) are still byte-identical to the frozen
v1.0.2 snapshot (SNAPSHOT below) before running any statistical step against them.

v1.0.2 (2026-09-14): PROBING_PROTOCOL.yaml, scripts/run_linear_probe.py, and
scripts/test_run_linear_probe.py were updated so that Kircher's per-cell-type stratification is read
from the protocol instead of inferred from the data (inference had shattered its 14 elements into
degenerate 1-3-group strata). Labels/splits/lib/* unchanged from v1.0.1.

Extraction itself already reads labels/splits/sequence_utils.py directly from the frozen snapshot
(see extraction_common.py) and is immune to a live update by construction. The executable scripts
stay in the live directory (they need write access under the live root for validate_embedding_
format.py / run_linear_probe.py's own path resolution -- see path_safety.py's PROJECT_ROOT), so
their protection is this explicit hash check rather than relocation, exactly as an acceptable
fallback for files that must remain writable-root-adjacent.

Also re-verifies live labels/splits/PROBING_PROTOCOL.yaml against the snapshot for completeness
(defense in depth -- extraction already doesn't depend on these live copies, but the statistical
scripts DO read live labels/splits, so this is the check that actually protects THAT read).

Exit code 0 = safe to proceed. Non-zero = STOP, live package has moved since the snapshot was taken.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = PKG_ROOT / "production" / "canonical_snapshot_v1.0.2"

PROTECTED_RELATIVE_PATHS = [
    "PROBING_PROTOCOL.yaml",
    "labels/siraj_single_labels.tsv.gz",
    "labels/abell_single_labels.tsv.gz",
    "labels/kircher_single_labels.tsv.gz",
    "splits/siraj_probe_folds.tsv",
    "splits/abell_probe_folds.tsv",
    "splits/kircher_probe_folds.tsv",
    "scripts/run_linear_probe.py",
    "scripts/validate_embedding_format.py",
    "scripts/test_run_linear_probe.py",
    "scripts/lib/__init__.py",
    "scripts/lib/group_folds.py",
    "scripts/lib/io_utils.py",
    "scripts/lib/path_safety.py",
    "scripts/lib/representations.py",
    "scripts/lib/sequence_utils.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if not SNAPSHOT.exists():
        print(f"FATAL: canonical snapshot not found at {SNAPSHOT}", file=sys.stderr)
        sys.exit(2)

    mismatches, missing = [], []
    for rel in PROTECTED_RELATIVE_PATHS:
        live_path = PKG_ROOT / rel
        snap_path = SNAPSHOT / rel
        if not live_path.exists():
            missing.append(f"live file missing: {rel}")
            continue
        if not snap_path.exists():
            missing.append(f"snapshot file missing: {rel}")
            continue
        live_hash, snap_hash = sha256_file(live_path), sha256_file(snap_path)
        status = "OK" if live_hash == snap_hash else "MISMATCH"
        print(f"  [{status}] {rel}", flush=True)
        if live_hash != snap_hash:
            mismatches.append(f"{rel}: live={live_hash[:12]}... snapshot={snap_hash[:12]}...")

    if mismatches or missing:
        print("\nFAILED -- live package has diverged from the frozen v1.0.2 snapshot:", file=sys.stderr)
        for m in mismatches + missing:
            print(f"  {m}", file=sys.stderr)
        print("\nSTOP. Do not proceed with extraction/validation/probing until reconciled.", file=sys.stderr)
        sys.exit(1)

    print(f"\nPASS -- all {len(PROTECTED_RELATIVE_PATHS)} protected files byte-identical to "
          f"{SNAPSHOT} (protocol_version 1.0.2). Safe to proceed.", flush=True)


if __name__ == "__main__":
    main()
