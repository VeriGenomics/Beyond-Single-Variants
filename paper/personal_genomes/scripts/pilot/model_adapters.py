"""Per-model load / encode / pool functions for the 100-gene pilot.

Every model is called through its native forward pass on a single
personalized (or reference, or isolated-variant) sequence -- never through a
ref/alt "variant effect" wrapper -- so that P_ref, delta(g,v), and the full
personalized haplotype prediction all live on the exact same output scale and
can be added/subtracted consistently.

Track and window choices, frozen here for the pilot:

- Enformer: target 5110 (CAGE:GM12878, CNhs12333), the exact track Huang et
  al.'s released script uses. Pooled as the mean of the 10 bins
  [443:453) around the center bin (448 of 896), matching Huang's "tss10"
  reduction in source_repo/enformer/run_enformer_reference.py. Runs the
  OFFICIAL DeepMind TF-Hub checkpoint (https://tfhub.dev/deepmind/enformer/1),
  not the EleutherAI HF/PyTorch port: a QC comparison found the HF port disagrees
  with Huang's released predictions for POLR3B (Spearman rho=0.71, offset
  ~+9, present even in the unpersonalized P_ref), while the TF-Hub checkpoint
  on the exact same sequences reproduces them almost exactly (Pearson r=1.0000,
  Spearman rho=0.9995, median|diff|=0.01). The mismatch is in the PyTorch
  port's weights/conversion, not in this pilot's sequence/window/pooling
  logic.
- Borzoi: targets 870+871 (GM12878 CAGE, + and - strand, CNhs12332), summed.
  Pooled as the mean of 33 bins centered on bin 3072, i.e. the same
  bin/radius already used by the single-variant Borzoi runner
  (paper/zero_shot/s2f_enformer_borzoi_alphagenome/scripts/run_borzoi_variant_predictions.py).
- AlphaGenome: local CAGE track indices 156 (+) and 429 (-) (GM12878),
  summed, at 128bp resolution. Pooled as the mean of 9 bins centered on bin
  512 (of 1024), matching a comparable ~1.1kb physical TSS window to the
  other two models. This pooling rule is fixed here for the
  pilot.

All three use CAGE as the closest trained proxy for LCL expression, matching
Huang et al.'s Enformer methodology.

- Evo2 (evo2_7b, the "-1m" context-extended checkpoint, max_seqlen=1,048,576):
  unlike the three track-based models above, Evo2 has no expression track at
  all -- P(sequence) is instead the model's own mean per-token
  log-likelihood under teacher forcing, via its native
  `Evo2.score_sequences([seq], reduce_method='mean')[0]`. This is a single
  forward pass per sequence. Window is 16,384bp -- an explicitly
  HARDWARE-CONSTRAINED choice, not a scientific one. A controlled
  context-length benchmark found 524,288bp and 131,072bp both
  OOM'd; 16,384bp and 32,768bp both ran cleanly in that benchmark (21.3 /
  30.3 GiB peak on a ~44-47GiB GPU); 65,536bp OOMs (the evo2_7b checkpoint's
  weights plus the Hyena FIR convolution's activation memory,
  `vortex/model/engine.py:compute_filter`/`parallel_fir`, leave no headroom
  beyond that on the 44-48 GB GPUs used). 32,768bp was tried for
  the real per-gene production workload and found impractically slow
  (~2x16,384bp's per-gene cost, pushing a single gene past a 90-minute
  budget) -- that run was kept only as a documentation data point, never
  used for production. 16,384bp is therefore the frozen choice: the largest
  context that is BOTH memory-stable and fast enough to be practical at
  this project's 500-gene x 421-individual scale.
  A batch-size scan at this frozen context fixed batch_size and
  use_kernels, verified for numerical parity against batch_size=1.
  Like every other model in this project, Evo2's window is frozen to its own
  real, measured constraint rather than forced to match another model's.
  Everything else -- P_ref, isolated delta(g,v), full/additive/R -- is
  identical in structure to the three models above; only the per-sequence
  scalar's definition changes.
  Nucleotide Transformer is NOT implemented here: its 12,282bp hard context
  ceiling and masked (not autoregressive) architecture make it fundamentally
  incompatible with this whole-sequence-scalar framework -- see
  scripts/pilot/run_pilot_nt.py for its own, differently-structured
  token-masking-based analogue of full-vs-additive.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

# torch is imported lazily inside the Borzoi/AlphaGenome/Evo2 functions
# below, not at module level: the Enformer branch runs under the
# chorus-enformer conda env, which has TensorFlow but no PyTorch, and this
# module must still be importable there.

WINDOWS = {"enformer": 393_216, "borzoi": 524_288, "alphagenome": 131_072, "evo2": 16_384}
EVO2_CHECKPOINT = (
    os.environ.get("HF_HOME", ".") + "/hub/models--arcinstitute--evo2_7b/"
    "snapshots/bda0089f92582d5baabf0f22d9fc85f3588f6b58/evo2_7b.pt"
)

_LUT = np.zeros(256, dtype=np.int8) + 4
_LUT[ord("A")] = 0
_LUT[ord("C")] = 1
_LUT[ord("G")] = 2
_LUT[ord("T")] = 3
_LUT[ord("N")] = 4


@dataclass
class ModelAdapter:
    name: str
    width: int
    load: "callable"
    encode: "callable"
    pool: "callable"
    batch_pool: "callable" = None  # optional: (model, list[seq]) -> list[float], for models that benefit from batching
    batch_size: int = 1


_ENFORMER_TF_FN = None  # lazily-built tf.function, cached across calls


def _load_enformer(device: str):
    import tensorflow as tf
    import tensorflow_hub as hub

    global _ENFORMER_TF_FN
    model = hub.load("https://tfhub.dev/deepmind/enformer/1").model

    @tf.function
    def predict_batch(x):
        return model.predict_on_batch(x)["human"]

    _ENFORMER_TF_FN = predict_batch
    return model


def _encode_enformer(seq: str, device: str) -> np.ndarray:
    idx = _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    out = np.zeros((len(seq), 4), dtype=np.float32)
    valid = idx < 4
    out[np.arange(len(seq))[valid], idx[valid]] = 1.0
    return out[np.newaxis]


def _pool_enformer(model, array: np.ndarray) -> float:
    out = _ENFORMER_TF_FN(array).numpy()[0]  # (896, 5313)
    return float(out[443:453, 5110].mean())


def _load_borzoi(device: str):
    from borzoi_pytorch import Borzoi

    model = Borzoi.from_pretrained("johahi/borzoi-replicate-0").to(device).eval()
    return model


def _encode_borzoi(seq: str, device: str):
    import torch

    idx = _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    one_hot = np.zeros((4, len(seq)), dtype=np.float32)
    valid = idx < 4
    one_hot[idx[valid], np.arange(len(seq))[valid]] = 1.0
    return torch.from_numpy(one_hot).unsqueeze(0).to(device)


SNP_BIN_BORZOI = 3072
BIN_RADIUS_BORZOI = 16


def _pool_borzoi(model, tensor) -> float:
    import torch

    with torch.no_grad():
        out = model(tensor).float()[0, [870, 871], :]
        lo = max(0, SNP_BIN_BORZOI - BIN_RADIUS_BORZOI)
        hi = min(out.shape[-1], SNP_BIN_BORZOI + BIN_RADIUS_BORZOI + 1)
        return float(out[:, lo:hi].sum(dim=0).mean().cpu())


def _load_alphagenome(device: str):
    from alphagenome_pytorch import AlphaGenome
    from alphagenome_pytorch.config import DtypePolicy

    root = __import__("pathlib").Path(__file__).resolve().parents[2]
    weights = root / "reference/alphagenome_model_all_folds.safetensors"
    model = AlphaGenome.from_pretrained(
        str(weights), device=device, dtype_policy=DtypePolicy.full_float32()
    ).eval()
    return model


def _encode_alphagenome(seq: str, device: str):
    import torch

    idx = _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    one_hot = np.zeros((len(seq), 4), dtype=np.float32)
    valid = idx < 4
    one_hot[np.arange(len(seq))[valid], idx[valid]] = 1.0
    return torch.from_numpy(one_hot).unsqueeze(0).to(device)


AG_CENTER_BIN = 512
AG_BIN_RADIUS = 4
AG_CAGE_LOCAL_IDX = (156, 429)


def _pool_alphagenome(model, tensor) -> float:
    import torch

    with torch.no_grad():
        device = tensor.device
        organism_index = torch.zeros(tensor.shape[0], dtype=torch.long, device=device)
        outputs = model(tensor, organism_index, resolutions=(128,), channels_last=True)
        cage = outputs["cage"][128][0, :, AG_CAGE_LOCAL_IDX].float().sum(dim=-1)
        lo = max(0, AG_CENTER_BIN - AG_BIN_RADIUS)
        hi = min(cage.shape[0], AG_CENTER_BIN + AG_BIN_RADIUS + 1)
        return float(cage[lo:hi].mean().cpu())


def _load_evo2(device: str):
    from evo2 import Evo2

    return Evo2(model_name="evo2_7b", local_path=EVO2_CHECKPOINT)


def _encode_evo2(seq: str, device: str) -> str:
    return seq  # Evo2.score_sequences takes raw uppercase strings directly


def _pool_evo2(model, seq: str) -> float:
    return float(model.score_sequences([seq], reduce_method="mean")[0])


EVO2_BATCH_SIZE = 4  # fastest parity-validated batch size at 16,384bp (0.350 vs 0.224 seq/s at bs=1)


def _pool_evo2_batch(model, seqs: list[str]) -> list[float]:
    return [float(s) for s in model.score_sequences(seqs, batch_size=len(seqs), reduce_method="mean")]


ADAPTERS = {
    "enformer": ModelAdapter("enformer", WINDOWS["enformer"], _load_enformer, _encode_enformer, _pool_enformer),
    "borzoi": ModelAdapter("borzoi", WINDOWS["borzoi"], _load_borzoi, _encode_borzoi, _pool_borzoi),
    "alphagenome": ModelAdapter(
        "alphagenome", WINDOWS["alphagenome"], _load_alphagenome, _encode_alphagenome, _pool_alphagenome
    ),
    "evo2": ModelAdapter(
        "evo2", WINDOWS["evo2"], _load_evo2, _encode_evo2, _pool_evo2,
        batch_pool=_pool_evo2_batch, batch_size=EVO2_BATCH_SIZE,
    ),
}


def get_adapter(name: str) -> ModelAdapter:
    if name not in ADAPTERS:
        raise ValueError(f"Unknown model {name!r}, expected one of {sorted(ADAPTERS)}")
    return ADAPTERS[name]


def predict_sequence(adapter: ModelAdapter, model, seq: str, device: str) -> float:
    tensor = adapter.encode(seq, device)
    return adapter.pool(model, tensor)


def predict_sequences(adapter: ModelAdapter, model, seqs: list[str], device: str) -> list[float]:
    """Predict a list of sequences, using the adapter's batch_pool (if it has
    one) in chunks of adapter.batch_size for speed; otherwise falls back to
    calling predict_sequence one at a time (identical to every model that
    doesn't define batch_pool -- zero behavior change for those)."""
    if not seqs:
        return []
    if adapter.batch_pool is None:
        return [predict_sequence(adapter, model, seq, device) for seq in seqs]
    results: list[float] = []
    for i in range(0, len(seqs), adapter.batch_size):
        chunk = seqs[i : i + adapter.batch_size]
        results.extend(adapter.batch_pool(model, chunk))
    return results
