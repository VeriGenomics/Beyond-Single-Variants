"""Atomic, restrictive, checksum-aware output helpers."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from path_safety import validate_write_path


def sha256_file(path: str | Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _temporary_for(path: Path) -> Path:
    validate_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o750)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    os.chmod(temporary, 0o640)
    return temporary


def _commit(temporary: Path, path: Path) -> None:
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    try:
        os.chmod(path, 0o640)
    except PermissionError:
        pass


def atomic_json(payload: Any, path: str | Path) -> None:
    destination = validate_write_path(path)
    temporary = _temporary_for(destination)
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
        _commit(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


# pandas renamed this keyword in 2.0; support both so the shared script runs on either side's env
_EOL_KWARG = "lineterminator" if pd.__version__ >= "2" else "line_terminator"


def atomic_tsv(frame: pd.DataFrame, path: str | Path, *, gzip_output: bool | None = None) -> None:
    destination = validate_write_path(path)
    compress = destination.suffix == ".gz" if gzip_output is None else gzip_output
    temporary = _temporary_for(destination)
    options = {"sep": "\t", "index": False, _EOL_KWARG: "\n"}
    try:
        if compress:
            # mtime=0 and a fixed compresslevel keep the gzip byte-identical across runs. Without
            # this, gzip stamps the current time into the header and the sha256 changes on every
            # rebuild -- which would make the package's byte-identity check meaningless.
            with open(temporary, "wb") as raw:
                # filename="" is essential too: GzipFile otherwise derives the stored name from
                # fileobj.name, which is the randomised atomic temp file, so the header -- and the
                # digest -- would differ on every run even with mtime pinned.
                with gzip.GzipFile(filename="", fileobj=raw, mode="wb",
                                   mtime=0, compresslevel=6) as gz:
                    with io.TextIOWrapper(gz, encoding="utf-8", newline="") as handle:
                        frame.to_csv(handle, **options)
        else:
            frame.to_csv(temporary, **options)
        _commit(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_npz(arrays: dict[str, np.ndarray], path: str | Path) -> None:
    destination = validate_write_path(path)
    temporary = _temporary_for(destination)
    try:
        with temporary.open("wb") as handle:
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        try:
            os.chmod(destination, 0o640)
        except PermissionError:
            pass
    finally:
        temporary.unlink(missing_ok=True)


def refuse_existing(path: str | Path) -> Path:
    destination = validate_write_path(path)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {destination}")
    return destination
