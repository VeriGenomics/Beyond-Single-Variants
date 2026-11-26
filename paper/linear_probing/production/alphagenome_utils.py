#!/usr/bin/env python3
"""Shared utilities for AlphaGenome embedding extraction and prediction."""

from __future__ import annotations

import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Tuple

import numpy as np
import pysam
import torch


WINDOW_LEN = 131_072
CENTER_BIN = WINDOW_LEN // 128 // 2
DEFAULT_EMB_BIN_RADIUS = 16
DEFAULT_ORGANISM_INDEX = 0
DEFAULT_HF_REPO = "gtca/alphagenome_pytorch"

_LUT = np.zeros(256, dtype=np.int8) - 1
_LUT[ord("A")] = 0
_LUT[ord("C")] = 1
_LUT[ord("G")] = 2
_LUT[ord("T")] = 3


def resolve_workspace_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def resolve_alphagenome_repo(path: str | None = None) -> Path:
    repo_path = Path(path) if path else (resolve_workspace_root() / "alphagenome-pytorch")
    if not repo_path.exists():
        raise FileNotFoundError(f"AlphaGenome repo not found: {repo_path}")
    return repo_path


def add_alphagenome_repo_to_syspath(repo_path: str | Path) -> Path:
    repo_path = resolve_alphagenome_repo(str(repo_path))
    src_path = repo_path / "src"
    if not src_path.exists():
        raise FileNotFoundError(f"AlphaGenome src directory not found: {src_path}")
    src_str = str(src_path)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    return src_path


def resolve_alphagenome_weights(path: str | None = None) -> Path:
    candidate = path or os.environ.get("ALPHAGENOME_WEIGHTS") or DEFAULT_HF_REPO
    weights_path = Path(candidate)
    if weights_path.exists():
        return weights_path
    return download_alphagenome_weights(candidate)


def download_alphagenome_weights(repo_id: str) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to download AlphaGenome weights from a repo id"
        ) from exc

    cache_dir = os.environ.get("HF_HOME")
    snapshot_path = Path(
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=["*.safetensors", "*.pth", "*.pt"],
            cache_dir=cache_dir,
        )
    )
    candidates = []
    for pattern in ("*.safetensors", "*.pth", "*.pt"):
        candidates.extend(snapshot_path.rglob(pattern))
    candidates = [path for path in candidates if path.is_file()]
    if not candidates:
        raise FileNotFoundError(f"No AlphaGenome weights found in Hugging Face snapshot for {repo_id}")
    candidates.sort(key=lambda p: (p.suffix != ".safetensors", -p.stat().st_size, str(p)))
    return candidates[0]


def load_alphagenome(weights_path: str | Path, repo_path: str | Path, device: torch.device):
    add_alphagenome_repo_to_syspath(repo_path)
    from alphagenome_pytorch import AlphaGenome

    model = AlphaGenome.from_pretrained(str(weights_path), device=device)
    model.eval()
    return model


def one_hot_nlc(seq: str) -> np.ndarray:
    b = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    idx = _LUT[b]
    x = np.zeros((idx.shape[0], 4), dtype=np.float32)
    keep = idx >= 0
    x[np.arange(idx.shape[0])[keep], idx[keep]] = 1.0
    return x


def fetch_window(fa: pysam.FastaFile, chrom: str, pos1: int, length: int = WINDOW_LEN) -> Tuple[int, str]:
    half = length // 2
    start0 = (pos1 - 1) - half
    end0 = start0 + length
    if start0 < 0:
        pad = -start0
        start0 = 0
        seq = "N" * pad + fa.fetch(chrom, start0, max(start0, end0 - pad)).upper()
    else:
        seq = fa.fetch(chrom, start0, end0).upper()
    if len(seq) < length:
        seq += "N" * (length - len(seq))
    return start0, seq


def apply_snp(seq: str, offset: int, alt: str) -> str:
    s = list(seq)
    s[offset] = alt.upper()
    return "".join(s)


def get_autocast_context(device: torch.device, enabled: bool, amp_dtype: str):
    if not enabled or device.type != "cuda":
        return nullcontext()
    dtype = torch.float16 if amp_dtype == "float16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)
