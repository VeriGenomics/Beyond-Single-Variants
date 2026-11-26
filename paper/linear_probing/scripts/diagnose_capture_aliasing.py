#!/usr/bin/env python3
"""Is `output.detach()` without `.clone()` corrupting ANY captured layer, in either model?

Both our NTBackend and vortex's evo2 capture path store `output.detach()`, which SHARES STORAGE
with the live tensor. If anything downstream writes into that memory, the captured value changes
underneath us. The visible symptom was Evo2's blocks.31 and norm coming out byte-identical in every
shard -- but a buffer-reuse bug need not announce itself that way. It can equally well partially
overwrite one layer's values with something unrelated, which looks like ordinary data and trips no
identity check.

So this does NOT just re-test the pair that showed the symptom. It captures every candidate layer
BOTH ways -- shared-storage detach (what extraction actually did) and detach().clone() (correct) --
and diffs all of them. That is the only way to bound the blast radius rather than assume it.

Also settles the Transformer-Engine fallback question by measuring real tensor dtypes at the
projection call, not by reading the stored parameter dtype.
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
from representations import Evo2Backend, NTBackend
HIST = Path(os.environ.get("PROBING_SOURCE_DATA", "."))
NT_CKPT = (HIST / "cache/huggingface/hub/models--InstaDeepAI--nucleotide-transformer-"
                  "v2-500m-multi-species/snapshots/06615c1660c892fc199840c18123f8385b3542a8")
NT_LAYERS = ["layer_1", "layer_7", "layer_15", "layer_22", "layer_28", "emb_layer_norm_after"]
EVO2_LAYERS = ["blocks.4", "blocks.10", "blocks.16", "blocks.24", "blocks.31", "norm"]

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()

if a.model == "nt":
    be = NTBackend(str(NT_CKPT)); layers = NT_LAYERS
    resolve = be.layer_module
    seq = "ACGT" * (NTBackend.CONTEXT // 4)
    ids = torch.tensor([be.tokenizer(seq, add_special_tokens=True)["input_ids"]],
                       dtype=torch.long, device="cuda")
    def run():
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=be.dtype):
            be.model.esm(input_ids=ids, attention_mask=torch.ones_like(ids), return_dict=True)
else:
    # bf16 native. The fp16 run that produced the earlier fp16-era aliasing result is
    # reproducible with half=True, but bf16 is what production extracts in, so that is what the
    # clone comparison must be verified against.
    be = Evo2Backend("evo2_7b", local_path=str(HIST/"envs/hf_cache/evo2_7b/evo2_7b.pt"))
    layers = EVO2_LAYERS
    resolve = be.model.get_submodule
    seq = "ACGT" * (Evo2Backend.CONTEXT // 4)
    ids = torch.tensor([be.evo2.tokenizer.tokenize(seq)], dtype=torch.long, device="cuda")
    def run():
        with torch.no_grad():
            be.model.forward(ids)

    print("="*78); print("TRANSFORMER-ENGINE FALLBACK: measured, not inferred"); print("="*78)
    proj = [(i, b.projections) for i, b in enumerate(be.model.blocks) if hasattr(b, "projections")]
    print(f"  blocks carrying `projections`: {len(proj)} of {len(be.model.blocks)}")
    print(f"  stored WEIGHT dtypes: {sorted({str(p.weight.dtype) for _, p in proj})}")
    seen_dt = {}
    def dt_hook(mod, args, out):
        t = out[0] if isinstance(out, tuple) else out
        seen_dt["in"] = str(args[0].dtype) if args and torch.is_tensor(args[0]) else None
        seen_dt["w"] = str(mod.weight.dtype); seen_dt["out"] = str(t.dtype)
        return None
    hh = proj[0][1].register_forward_hook(dt_hook)
    try: run()
    finally: hh.remove()
    print(f"  RUNTIME at blocks.{proj[0][0]}.projections -> input {seen_dt.get('in')}, "
          f"weight {seen_dt.get('w')}, output {seen_dt.get('out')}")
    print("  note: fallback forward is F.linear(x.to(self.weight.dtype), ...) -- it FOLLOWS the")
    print("        weight dtype rather than hardcoding bf16 the way FlashFFTConv does.")
    print(f"  VERDICT: {'fp16 on the real path' if seen_dt.get('out')=='torch.float16' else 'NOT fp16 -- revisit the fp16 precision assumption'}\n")

# capture every layer BOTH ways in ONE pass, so the comparison is apples to apples
shared, cloned = {}, {}
def mk(name):
    def fn(_m, _a, out):
        t = out[0] if isinstance(out, tuple) else out
        shared[name] = t.detach()            # what extraction actually stored
        cloned[name] = t.detach().clone()    # what it should have stored
        return None
    return fn
h = [resolve(n).register_forward_hook(mk(n)) for n in layers]
try: run()
finally:
    for x in h: x.remove()

print("="*78); print(f"{a.model.upper()}: shared-storage detach() vs detach().clone(), ALL layers")
print("="*78)
corrupted = []
nonfinite = []
for n in layers:
    s, c = shared[n].float().cpu(), cloned[n].float().cpu()
    nf = float((~torch.isfinite(s)).float().mean())
    same = torch.equal(s, c)
    delta = float((s - c).abs().max())
    flag = ""
    if nf > 0:
        nonfinite.append(n)
        # NaN makes torch.equal False even for bit-identical tensors, so the comparison below is
        # meaningless for this layer -- say so rather than letting it read as a clone difference
        flag = f"  <-- {100*nf:.1f}% NON-FINITE: comparison meaningless"
    print(f"  {n:24} identical={str(same):5}  max|shared-cloned| {delta:.6e}{flag}")
    if not same and nf == 0: corrupted.append(n)
if nonfinite:
    print(f"\n  NON-FINITE LAYERS: {nonfinite} -- these are a dtype/range failure, NOT an aliasing"
          f" result. Fix that first; the clone verdict is undefined for them.")

print("\n  duplicate pairs among CLONED (correct) captures:")
dups = [(x, y) for i, x in enumerate(layers) for y in layers[i+1:]
        if torch.equal(cloned[x], cloned[y])]
print(f"    {dups if dups else 'none -- all six layers are distinct'}")
print("  duplicate pairs among SHARED (as-extracted) captures:")
sdups = [(x, y) for i, x in enumerate(layers) for y in layers[i+1:]
         if torch.equal(shared[x], shared[y])]
print(f"    {sdups if sdups else 'none'}")

print("\n" + "="*78)
if corrupted:
    print(f"  BLAST RADIUS: {len(corrupted)} of {len(layers)} layers differ -> {corrupted}")
    print("  These layers' extracted values are UNVERIFIED and must be re-extracted.")
else:
    print(f"  BLAST RADIUS: none. All {len(layers)} layers byte-identical either way.")
    print("  The missing .clone() did not corrupt anything in this configuration,")
    print("  but is still fixed defensively -- it is a latent hazard, not a safe idiom.")
