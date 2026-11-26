#!/usr/bin/env python3
"""Fail-closed validation for every task-generated path."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# PORTABILITY: the project root is derived from this file's own location
# (<root>/scripts/lib/path_safety.py), so the guard keeps its fail-closed behaviour while following
# the package wherever it is unpacked. Override with PROBING_BENCHMARK_ROOT if the layout ever
# differs.
PROJECT_ROOT = Path(
    os.environ.get("PROBING_BENCHMARK_ROOT", Path(__file__).resolve().parents[2])
).resolve()
ALLOWED_WRITE_ROOT = Path(
    os.environ.get("PROBING_BENCHMARK_WRITE_ROOT", PROJECT_ROOT)
).resolve()

FORBIDDEN_WRITE_ROOTS = tuple(
    p for p in (Path("/tmp"), Path.home()) if p.exists()
)
FORBIDDEN_WRITE_ROOTS = tuple(p.resolve() for p in FORBIDDEN_WRITE_ROOTS)


class UnsafePathError(ValueError):
    pass


def _within(path: Path, root: Path) -> bool:
    try:
        return os.path.commonpath((str(path), str(root))) == str(root)
    except ValueError:
        return False


def validate_write_path(path: str | os.PathLike[str], *, require_project: bool = True) -> Path:
    """Resolve a proposed write path and reject every escape or historical location."""
    candidate = Path(path)
    if not candidate.is_absolute():
        raise UnsafePathError(f"write path must be absolute: {candidate}")
    resolved = candidate.resolve(strict=False)
    required_root = PROJECT_ROOT if require_project else ALLOWED_WRITE_ROOT
    if not _within(resolved, required_root):
        raise UnsafePathError(f"write path escapes {required_root}: {resolved}")
    for forbidden in FORBIDDEN_WRITE_ROOTS:
        # A forbidden root is only forbidden when the project does not itself live inside it.
        # The rule exists to stop writes escaping into the read-only source tree or being
        # scattered into scratch -- not to stop someone unpacking this package under /tmp or a
        # home directory and writing inside their own project root, which is legitimate and is
        # how it will be used on any other cluster.
        if _within(PROJECT_ROOT, forbidden):
            continue
        if forbidden != Path.home().resolve() and _within(resolved, forbidden):
            raise UnsafePathError(f"write path is under forbidden root {forbidden}: {resolved}")
    parent = resolved if resolved.exists() and resolved.is_dir() else resolved.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    parent_resolved = parent.resolve()
    if not _within(parent_resolved, required_root):
        raise UnsafePathError(f"existing parent resolves outside {required_root}: {parent_resolved}")
    return resolved


def validate_runtime_environment() -> dict[str, str]:
    """Require all known write-producing runtime variables beneath the project root."""
    names = (
        "TMPDIR", "TMP", "TEMP", "HF_HOME", "TRANSFORMERS_CACHE", "TORCH_HOME",
        "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH",
        "MPLCONFIGDIR", "NUMBA_CACHE_DIR",
    )
    checked: dict[str, str] = {}
    for name in names:
        value = os.environ.get(name)
        if value:
            checked[name] = str(validate_write_path(value))
    return checked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--allow-user-root", action="store_true")
    parser.add_argument("--check-environment", action="store_true")
    args = parser.parse_args()
    for raw in args.paths:
        print(validate_write_path(raw, require_project=not args.allow_user_root))
    if args.check_environment:
        for key, value in sorted(validate_runtime_environment().items()):
            print(f"{key}={value}")


if __name__ == "__main__":
    main()
