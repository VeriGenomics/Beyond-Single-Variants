"""Frozen-representation extraction backends for NT and Evo2.

Both backends implement the same contract, so the pooling and delta convention are defined once and
cannot drift between models:

    backend.embed(items, layers) -> {layer_name: ndarray (n_items, dim)}

where each item is a (sequence, center) pair and the returned vector is the MEAN of the hidden
states over every token overlapping the designed-oligo window around ``center``.

POOLING WINDOW (mean_local over the full designed oligo)
    Verified by census over all 365,762 rows of Siraj's stable2.txt.gz: every one of the 336,475
    usable oligo pairs differs at exactly one base, and that base is at offset -1 from the oligo
    centre in all 336,475 -- distributions are single-valued, not merely dominant. The oligo is
    therefore exactly variant-centred, and the window in context coordinates is

        [center - 99, center + 100]     inclusive, i.e. 200 bases

    99 upstream, the variant, 100 downstream.

    NT tokenises non-overlapping 6-mers after a CLS token, so base b lives in token 1 + b // 6 and
    a token is included when its 6-base span intersects the window at all. Evo2 is character-level,
    so token index equals base index. Both therefore pool "every token carrying oligo sequence",
    which is the same biological span despite different tokenisations.

FEATURE CONVENTION
    delta_z = z_alt - z_ref, matching the ALT-minus-REF sign of every experimental label. Never
    [z_ref, z_alt] concatenation, never the reverse sign.

Weights are loaded in eval mode under no_grad and are never updated. Nothing here writes to disk.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

OLIGO_UPSTREAM = 99
OLIGO_DOWNSTREAM = 100
OLIGO_SPAN = OLIGO_UPSTREAM + 1 + OLIGO_DOWNSTREAM  # 200


@dataclass
class Item:
    sequence: str
    center: int


def oligo_base_window(center: int, length: int) -> tuple[int, int]:
    """Inclusive [start, end] base window of the designed oligo inside the model context."""
    start, end = center - OLIGO_UPSTREAM, center + OLIGO_DOWNSTREAM
    if start < 0 or end >= length:
        raise ValueError(f"oligo window [{start},{end}] escapes context of length {length}")
    return start, end


class Backend:
    name = "base"

    def module_inventory(self) -> list[tuple[str, str, tuple | None]]:
        """(qualified name, class name, output shape if known) for every module in the model.

        Captured so the eventual layer choice is traceable to what was actually inspected, rather
        than reconstructed from memory or from a config file that may not match the loaded object.
        """
        raise NotImplementedError

    def embed(self, items: list[Item], layers: list[str]) -> dict[str, np.ndarray]:
        raise NotImplementedError


# --------------------------------------------------------------------------------------
# Nucleotide Transformer
# --------------------------------------------------------------------------------------

class NTBackend(Backend):
    name = "nt"
    CONTEXT = 12282          # 2047 non-overlapping 6-mers + CLS
    PHASE = 3
    KMER = 6
    EXPECTED_TOKENS = 2048

    def __init__(self, checkpoint: str, device: str = "cuda", dtype=None):
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        # FLOAT32 IS REQUIRED, NOT A PREFERENCE. Measured on A100 (qc/nt_batch_invariance_
        # diagnosis.json): under bfloat16 the SAME sequences embedded at microbatch 2 versus
        # microbatch 1 differ by 31% of mean|z| -- and because delta_z is a difference of two
        # large, nearly-parallel vectors (mean|z| 1.82, mean|delta_z| 0.149), that drift is
        # 1059% of the mean feature magnitude, with cosine similarity 0.964 instead of 1.0.
        # The error does NOT cancel between z_ref and z_alt: interleaving them into one
        # microbatch reproduced the drift exactly. Under float32 every batching produced
        # bitwise-identical output (0.0e+00, cosine 1.000000). bf16's 8-bit mantissa cannot
        # absorb cuBLAS reduction-order changes across batch shapes.
        if dtype is None:
            dtype = torch.float32
        self.dtype = dtype

        # NT v2 ships custom modelling code (esm_config.py / modeling_esm.py) INSIDE the pinned
        # local snapshot, so trust_remote_code executes vetted local files rather than fetching
        # anything. local_files_only keeps it offline. Same pattern as every prior NT run in this
        # project (abell_nt/scoring.py, scripts/verify_nt.py), against the same pinned revision.
        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=True)
        self.model = AutoModelForMaskedLM.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=True, torch_dtype=dtype)
        self.model.eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.encoder = self.model.esm.encoder
        self.n_layers = len(self.encoder.layer)

    def module_inventory(self):
        return [(n, type(m).__name__, None) for n, m in self.model.named_modules()]

    def layer_module(self, layer: str):
        """'layer_<k>' for 1-based transformer blocks, or 'emb_layer_norm_after' for the final norm."""
        if layer == "emb_layer_norm_after":
            return self.encoder.emb_layer_norm_after
        if layer.startswith("layer_"):
            k = int(layer.split("_")[1])
            if not 1 <= k <= self.n_layers:
                raise ValueError(f"NT layer {k} out of range 1..{self.n_layers}")
            return self.encoder.layer[k - 1]
        raise ValueError(f"unrecognised NT layer name: {layer}")

    def token_span(self, center: int) -> tuple[int, int]:
        """Inclusive token range (CLS-offset) covering every 6-mer overlapping the oligo window."""
        start_b, end_b = oligo_base_window(center, self.CONTEXT)
        return 1 + start_b // self.KMER, 1 + end_b // self.KMER

    @torch.no_grad()
    def embed(self, items: list[Item], layers: list[str]) -> dict[str, np.ndarray]:
        ids = [self.tokenizer(it.sequence, add_special_tokens=True, truncation=False)["input_ids"]
               for it in items]
        lengths = {len(x) for x in ids}
        if lengths != {self.EXPECTED_TOKENS}:
            raise ValueError(f"unexpected NT token lengths: {sorted(lengths)}")
        spans = [self.token_span(it.center) for it in items]
        batch = torch.tensor(ids, dtype=torch.long, device=self.device)

        captured: dict[str, torch.Tensor] = {}

        def hook(name):
            def fn(_m, _a, output):
                # .clone() is REQUIRED, not defensive style. detach() shares storage with the live
                # tensor, so anything the model writes into that buffer afterwards silently mutates
                # what we captured -- a wrong answer with no error. A hook must also return None;
                # returning a value replaces the module's output (this project hit that too).
                captured[name] = (output[0] if isinstance(output, tuple)
                                  else output).detach().clone()
                return None
            return fn

        handles = [self.layer_module(l).register_forward_hook(hook(l)) for l in layers]
        try:
            # autocast is required, not cosmetic: NT's custom modelling code builds the extended
            # attention mask in float32, which collides with bf16 value tensors inside attention
            # ("expected scalar type BFloat16 but found Float") when called without it. Calling the
            # bare esm encoder rather than the MaskedLM head also skips the unused LM projection.
            # Same call shape as every prior NT run in this project.
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=self.dtype):
                self.model.esm(input_ids=batch, attention_mask=torch.ones_like(batch),
                               return_dict=True)
        finally:
            for h in handles:
                h.remove()

        out = {}
        for layer, hidden in captured.items():
            pooled = torch.stack([hidden[i, a:b + 1].float().mean(0)
                                  for i, (a, b) in enumerate(spans)])
            out[layer] = pooled.cpu().numpy().astype(np.float64)
        return out


# --------------------------------------------------------------------------------------
# Evo2
# --------------------------------------------------------------------------------------

class Evo2Backend(Backend):
    name = "evo2"
    CONTEXT = 8192           # character-level tokens

    def __init__(self, model_name: str = "evo2_7b", device: str = "cuda",
                 local_path: str | None = None, half: bool = False):
        from evo2 import Evo2

        # local_path points at the already-merged checkpoint, so nothing is downloaded and
        # nothing is written into the read-only HF cache during a run
        self.evo2 = Evo2(model_name, local_path=local_path) if local_path else Evo2(model_name)

        # Evo2 runs its NATIVE BFLOAT16 (this reverses an earlier fp16 choice). float16 is fatal here -- it produced
        # NaN in 100% of values at blocks.31 and norm (6,291,456 of 6,291,456, in both Abell and
        # Kircher). fp16 tops out at 65504 while bf16 reaches ~3.4e38, and Evo2's deep-block
        # activations exceed the fp16 range. The model was trained and shipped in bf16; forcing the
        # narrower-exponent format breaks exactly the layers whose activations run largest.
        #
        # The earlier fp16 choice was validated on blocks.24 (the pilot's mid-stack probe layer) and
        # never checked at blocks.31/norm -- the deepest layers, which is where overflow was always
        # most likely. That gap is the actual mistake, not the reasoning about mantissa bits.
        #
        # Cost of reverting: bf16's 8 mantissa bits versus fp16's 11, i.e. the precision limitation
        # the fp16 choice was trying to avoid. That is a real but survivable cost; NaN is not survivable.
        # `half=True` is retained ONLY so the diagnostic can still reproduce the fp16 failure.
        #
        # Superseded fp16 rationale follows for the record:
        # FLOAT16, NOT THE NATIVE BFLOAT16. float32 is architecturally impossible here:
        # vortex/model/attention.py:97 asserts qkv.dtype in [float16, bfloat16], so Evo2's
        # flash-attention kernels have no fp32 path (confirmed on an H200 with 143 GB free, i.e.
        # not a memory limit). Of the two dtypes the architecture permits, fp16 carries 11 mantissa
        # bits against bf16's 8. That matters because delta_z is a small difference of larger
        # vectors -- mean|z| 0.090 vs mean|delta_z| 0.0051, a 17.7x amplification of relative error.
        # Measured: bf16 and fp16 disagree on the same variants' delta_z at cosine 0.9867, so bf16
        # has demonstrably not converged. fp16 is bitwise batch-invariant across microbatch 1/2/4,
        # so it is reproducible as well as finer.
        if half:
            self.evo2.model.half()

        # Verify no sub-component silently pins bfloat16 despite the .half() above.
        # vortex/model/model.py:668 hardcodes `FlashFFTConv(config.seqlen, dtype=torch.bfloat16)`
        # -- not read from config and not following the model's dtype -- and
        # vortex/model/engine.py:381 casts `x1v.to(dtype=torch.bfloat16)`. Both sit behind the
        # `use_flashfft` gate, and evo2-7b-1m.yml sets `use_flashfft: False`, so model.py takes the
        # else branch (flash_fft = None) and engine.py takes the `elif long_fir_threshold is None`
        # branch, which computes the long-filter FFT in FLOAT32. flashfftconv is also not installed
        # in this env, an independent second reason. Asserted rather than trusted, because the whole
        # fp16-over-bf16 argument assumes no hidden bf16 stage in the active path.
        cfg = self.evo2.model.config
        if cfg.get("use_flashfft", False):
            raise RuntimeError(
                "use_flashfft is enabled: FlashFFTConv is hardcoded to bfloat16 "
                "(vortex/model/model.py:668) and engine.py:381 force-casts x1v to bfloat16, so the "
                "forward pass would NOT be uniformly float16 and the fp16 precision argument would "
                "not hold as stated.")
        if getattr(self.evo2.model, "flash_fft", None) is not None:
            raise RuntimeError("flash_fft is instantiated despite use_flashfft=False")
        self.flashfft_disabled = True
        self.model = self.evo2.model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.model_name = model_name

    def module_inventory(self):
        return [(n, type(m).__name__, None) for n, m in self.model.named_modules()]

    def token_span(self, center: int) -> tuple[int, int]:
        """Character tokenisation: token index equals base index, so the window maps directly."""
        return oligo_base_window(center, self.CONTEXT)

    @torch.no_grad()
    def embed(self, items: list[Item], layers: list[str]) -> dict[str, np.ndarray]:
        ids = [self.evo2.tokenizer.tokenize(it.sequence) for it in items]
        lengths = {len(x) for x in ids}
        if len(lengths) != 1:
            raise ValueError(f"ragged Evo2 token lengths: {sorted(lengths)}")
        spans = [self.token_span(it.center) for it in items]
        batch = torch.tensor(np.array(ids), dtype=torch.long, device=self.device)

        # We deliberately do NOT use evo2.forward(return_embeddings=True): its hook stores
        # `output.detach()` with no .clone() (evo2/models.py:~96), sharing storage with the live
        # tensor. Vendor code is read-only, so we register equivalent hooks that clone instead.
        captured: dict[str, torch.Tensor] = {}

        def _capture(name):
            def fn(_m, _a, out):
                captured[name] = (out[0] if isinstance(out, tuple) else out).detach().clone()
                return None
            return fn

        handles = [self.model.get_submodule(l).register_forward_hook(_capture(l)) for l in layers]
        try:
            with torch.no_grad():
                self.model.forward(batch)
        finally:
            for h in handles:
                h.remove()
        missing = [l for l in layers if l not in captured]
        if missing:
            raise ValueError(f"Evo2 layers never fired during forward: {missing}")

        out = {}
        for layer, hidden in captured.items():
            if hidden.shape[1] != batch.shape[1]:
                raise ValueError(
                    f"Evo2 layer {layer} returned sequence length {hidden.shape[1]} != "
                    f"input {batch.shape[1]}; pooling indices would be misaligned")
            pooled = torch.stack([hidden[i, a:b + 1].float().mean(0)
                                  for i, (a, b) in enumerate(spans)])
            out[layer] = pooled.cpu().numpy().astype(np.float64)
        return out


def delta_z(z_ref: np.ndarray, z_alt: np.ndarray) -> np.ndarray:
    """The primary feature. ALT minus REF, matching the experimental label sign convention."""
    return z_alt - z_ref
