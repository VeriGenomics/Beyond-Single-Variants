#!/usr/bin/env python3
"""Turn the capture-aliasing diagnostic logs into a machine-readable verdict.

The decision rule was written down BEFORE the results existed
(qc/pre_clone_fix_extraction_inventory.json) so the outcome could not be rationalised after the
fact. This script applies that rule mechanically to each model's log and writes
qc/capture_aliasing_verdict.json, which run_layer_sweep.py refuses to run without.

Decision rule, per model:
    no layer differs shared-vs-cloned            -> cleared, no re-extraction
    only the known duplicate pair is affected    -> cleared, but the duplicate layer is EXCLUDED
                                                    from the sweep (it is not a distinct point)
    any other layer differs                      -> NOT cleared; that model's embeddings are
                                                    unverified and must be wiped and re-extracted
                                                    in full, never resumed onto

Usage:  python3 scripts/record_aliasing_verdict.py --evo2-log logs/alias_evo2_<id>.out \
                                                   --nt-log   logs/alias_nt_<id>.out
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

from path_safety import PROJECT_ROOT  # noqa: E402

KNOWN_DUPLICATE_PAIR = {"evo2": ("blocks.31", "norm")}

# A NaN/Inf layer makes the whole shared-vs-cloned comparison MEANINGLESS, and silently so:
# torch.equal() returns False for two bit-identical tensors when they contain NaN, because
# NaN != NaN. Evo2's blocks.31 and norm reported `identical=False, max|shared-cloned| nan` and this
# script would have read that as "cloning changed real values -> wipe and re-extract" when the true
# cause was that both sides were garbage. Non-finite output is its own finding and must short-circuit
# the aliasing judgement rather than be folded into it.
NONFINITE = ("nan", "inf", "-inf")
LINE = re.compile(r"^\s{2}(\S+)\s+identical=(True|False)\s+max\|shared-cloned\|\s+(\S+)")


def parse(log: Path) -> dict:
    if not log.exists():
        raise SystemExit(f"log not found: {log}")
    text = log.read_text()
    layers = {}
    for line in text.splitlines():
        m = LINE.match(line)
        if m:
            layers[m.group(1)] = {"identical": m.group(2) == "True", "max_abs_diff": m.group(3)}
    if not layers:
        raise SystemExit(f"no per-layer comparison lines found in {log} -- did the job finish?")

    dup_cloned = re.search(r"duplicate pairs among CLONED.*?\n\s+(.*)", text)
    dup_shared = re.search(r"duplicate pairs among SHARED.*?\n\s+(.*)", text)
    te = re.search(r"RUNTIME at (\S+) -> input (\S+), weight (\S+), output (\S+)", text)
    weights = re.search(r"stored WEIGHT dtypes: (\[.*?\])", text)
    manual = [l.strip() for l in text.splitlines() if "manual RMSNorm" in l]
    return {
        "layers": layers,
        "duplicates_after_clone": dup_cloned.group(1).strip() if dup_cloned else None,
        "duplicates_before_clone": dup_shared.group(1).strip() if dup_shared else None,
        "te_runtime_dtypes": ({"module": te.group(1), "input": te.group(2),
                               "weight": te.group(3), "output": te.group(4)} if te else None),
        "te_stored_weight_dtypes": weights.group(1) if weights else None,
        "manual_rmsnorm_lines": manual,
    }


def judge(model: str, parsed: dict) -> dict:
    nonfinite = [n for n, v in parsed["layers"].items()
                 if str(v["max_abs_diff"]).strip().lower().lstrip("+-").startswith(NONFINITE)]
    if nonfinite:
        return {
            "cleared": False,
            "verdict_type": "NON_FINITE_OUTPUT",
            "layers_with_nonfinite_output": nonfinite,
            "layers_changed_by_clone": [],
            "excluded_layers": sorted(nonfinite),
            "action": (
                f"NOT CLEARED, and NOT an aliasing result: layers {nonfinite} produced NaN/Inf, so "
                f"the shared-vs-cloned comparison is meaningless for them (torch.equal is False for "
                f"bit-identical NaN tensors). Diagnose the non-finite output first; re-run this "
                f"verdict only once every layer returns finite values."),
            **parsed,
        }

    changed = [n for n, v in parsed["layers"].items() if not v["identical"]]
    known = set(KNOWN_DUPLICATE_PAIR.get(model, ()))
    excluded: list[str] = []

    if not changed:
        cleared, action = True, "no re-extraction: cloning changes nothing"
    elif set(changed) <= known:
        cleared = True
        excluded = sorted(known - {"blocks.31"}) or sorted(known)
        action = (f"cleared, but re-extract the affected layer(s) {changed} and exclude "
                  f"{excluded} from the sweep until re-extracted")
    else:
        cleared = False
        action = (f"NOT CLEARED: layers {changed} differ under cloning. Wipe and re-extract "
                  f"{model} in full -- the resume logic would otherwise keep stale shards.")

    # a duplicate that SURVIVES cloning is a model finding, not a capture bug
    if parsed["duplicates_after_clone"] and "none" not in parsed["duplicates_after_clone"].lower():
        for pair in re.findall(r"\('([^']+)', '([^']+)'\)", parsed["duplicates_after_clone"]):
            excluded.append(pair[1])
            action += (f" | {pair[0]} and {pair[1]} remain identical even WITH cloning: a genuine "
                       f"model property, so {pair[1]} is not a distinct sweep point")

    return {"cleared": cleared, "verdict_type": "ALIASING",
            "layers_with_nonfinite_output": [], "layers_changed_by_clone": changed,
            "excluded_layers": sorted(set(excluded)), "action": action, **parsed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # Either log alone is enough. The two diagnostics queue independently (Evo2 waits on a bigger
    # allocation), and there is no reason NT's sweep should be blocked on Evo2's verdict once NT's
    # own has landed. Recording is therefore incremental: a later run MERGES the other model in
    # rather than overwriting, and the sweep gate already checks only the models it was asked for.
    ap.add_argument("--evo2-log", default="")
    ap.add_argument("--nt-log", default="")
    ap.add_argument("--root", default=str(PROJECT_ROOT))
    args = ap.parse_args()
    root = Path(args.root).resolve()

    out = root / "qc/capture_aliasing_verdict.json"
    existing = json.loads(out.read_text()) if out.exists() else {}
    models = dict(existing.get("models", {}))

    for name, log in (("evo2", args.evo2_log), ("nt", args.nt_log)):
        if log:
            models[name] = judge(name, parse(Path(log)))
    if not models:
        raise SystemExit("give at least one of --evo2-log / --nt-log")

    pending = [m for m in ("nt", "evo2") if m not in models]
    all_clear = all(m["cleared"] for m in models.values())
    payload = {
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": (("all recorded models cleared" if all_clear else
                     "NOT all recorded models cleared -- see per-model action")
                    + (f"; still awaiting: {pending}" if pending else "")),
        "models_pending_diagnosis": pending,
        "decision_rule_source": "qc/pre_clone_fix_extraction_inventory.json (written before results)",
        "models": models,
    }
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    for name, m in models.items():
        print(f"=== {name} ===")
        print(f"  cleared            : {m['cleared']}")
        if m.get("layers_with_nonfinite_output"):
            print(f"  NON-FINITE layers  : {m['layers_with_nonfinite_output']}")
        print(f"  changed by cloning : {m['layers_changed_by_clone'] or 'none'}")
        print(f"  excluded layers    : {m['excluded_layers'] or 'none'}")
        print(f"  action             : {m['action']}")
        if m["te_runtime_dtypes"]:
            print(f"  TE runtime dtypes  : {m['te_runtime_dtypes']}")
        for line in m["manual_rmsnorm_lines"]:
            print(f"  {line}")
    if pending:
        print(f"\nstill awaiting diagnostics for: {pending} "
              f"(their sweeps stay blocked; the recorded model's does not)")
    print(f"wrote {out.relative_to(root)}")


if __name__ == "__main__":
    main()
