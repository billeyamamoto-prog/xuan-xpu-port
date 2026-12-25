#!/usr/bin/env python3
# parity_check.py — compare a module's output vs ComfyUI/torch gold output.
#
# Computes relL2 = ||out - gold|| / ||gold|| and max abs diff, compares against
# per-module budgets. The actual output file path(s) are module-specific; this
# script is a generic helper invoked by harness_core.py with --module and --gold.
#
# Pure host Python 3 (stdlib + optional numpy). No GPU.
#
# Usage:
#   python3 parity_check.py --module <name> --gold <gold_dir> [--output <out_path>] [--budget-relL2 <f>] [--budget-maxdiff <f>]
#
# Original code, Apache-2.0. Public information only.
import argparse
import json
import os
import sys
from pathlib import Path

try:
    import numpy as np  # optional
except Exception:  # pragma: no cover
    np = None


def _load_numeric(path: Path):
    """Load a numeric file as float32 array. Supports .npy and raw binary."""
    if np is None:
        raise RuntimeError("numpy required for parity comparison")
    if path.suffix == ".npy":
        return np.load(path).astype(np.float32)
    # raw binary float32 little-endian
    return np.fromfile(path, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Parity check vs ComfyUI/torch gold")
    parser.add_argument("--module", required=True, help="module name")
    parser.add_argument("--gold", required=True, help="gold output dir")
    parser.add_argument("--output", default=None, help="module output file/dir (optional)")
    parser.add_argument("--budget-relL2", type=float, default=3.0e-3)
    parser.add_argument("--budget-maxdiff", type=float, default=2.0e-3)
    args = parser.parse_args()

    gold_dir = Path(args.gold)
    gold_file = None
    for cand in (gold_dir / f"{args.module}.npy", gold_dir / f"{args.module}.bin",
                 gold_dir / f"{args.module}.gold"):
        if cand.exists():
            gold_file = cand; break
    if gold_file is None:
        print(json.dumps({"module": args.module, "status": "SKIP",
                          "detail": f"no gold file for {args.module} in {gold_dir}"}))
        return 0

    output = Path(args.output) if args.output else None
    if output is None:
        # look for module output in CWD results
        for cand in (Path.cwd() / f"{args.module}.out.npy", Path.cwd() / f"{args.module}.npy",
                     Path.cwd() / f"{args.module}.bin"):
            if cand.exists():
                output = cand; break
    if output is None or not output.exists():
        print(json.dumps({"module": args.module, "status": "SKIP",
                          "detail": "no module output file found"}))
        return 0

    try:
        gold = _load_numeric(gold_file)
        out = _load_numeric(output)
    except Exception as e:
        print(json.dumps({"module": args.module, "status": "ERROR",
                          "detail": str(e)}))
        return 1

    if gold.shape != out.shape:
        print(json.dumps({
            "module": args.module, "status": "FAIL",
            "detail": f"shape mismatch: gold {gold.shape} vs output {out.shape}"}))
        return 0

    diff = out - gold
    denom = np.sum(gold * gold)
    relL2 = float(np.sqrt(np.sum(diff * diff) / denom)) if denom > 0 else float(np.max(np.abs(diff)))
    maxdiff = float(np.max(np.abs(diff)))

    ok = relL2 <= args.budget_relL2 and maxdiff <= args.budget_maxdiff
    print(json.dumps({
        "module": args.module, "status": "PASS" if ok else "FAIL",
        "relL2": relL2, "max_abs_diff": maxdiff,
        "budget_relL2": args.budget_relL2, "budget_max_diff": args.budget_maxdiff,
        "detail": f"relL2={relL2:.6e} maxdiff={maxdiff:.6e}",
    }))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
