#!/usr/bin/env python3
# parity_export.py — compare ComfyUI gold probe outputs vs XPU module outputs.
#
# Loads captured .npz activations (from gold_probe.py) and optional gold .npz
# files, computes relL2 / max abs diff, shape / dtype / NaN checks, and writes
# a JSON report compatible with xpu-validation-harness python/parity_check.py
# (module, status, relL2, max_abs_diff, budget_relL2, budget_max_diff, detail).
#
# Skips gracefully: missing modules, missing weights, missing gold → SKIP,
# never crash. Pure host Python 3 (stdlib + optional numpy). No GPU.
#
# Usage (on B70 / owner venv):
#   python3 python/parity_export.py \
#       --captured build/gold_probe_out \
#       --gold build/comfyui_gold \
#       --module qwen3vl_te \
#       --out build/parity_report.json \
#       --budget-relL2 3.0e-3 --budget-maxdiff 2.0e-3
#
# Original code, Apache-2.0. Public information only; no private paths/keys/
# personal data.
# Not executed here (no ComfyUI / PyTorch / B70 in this environment).

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Allow running standalone from module root.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from probe_compat import HAS_NUMPY, load_npz, save_json  # noqa: E402


def _load_array(path: Path) -> Optional[Any]:
    """Load a numeric array from .npz (first array) or .npy or .bin (float32).
    Returns None if numpy unavailable or file missing/unreadable."""
    if not HAS_NUMPY:
        return None
    if not path.is_file():
        return None
    try:
        if path.suffix == ".npz":
            with np_load(str(path)) as z:
                if len(z.files) == 0:
                    return None
                return z[z.files[0]]
        if path.suffix == ".npy":
            return __import__("numpy").load(path).astype(__import__("numpy").float32)
        # raw binary float32 little-endian
        return __import__("numpy").fromfile(path, dtype=__import__("numpy").float32)
    except Exception:
        return None


# lazy import to avoid hard dependency at module import time
def np_load(path):
    import numpy as np
    return np.load(path)


def compute_rel_l2(out: Any, gold: Any) -> Tuple[float, float]:
    """Compute relL2 and max abs diff between two arrays."""
    import numpy as np
    of = np.asarray(out, dtype=np.float32).reshape(-1)
    gf = np.asarray(gold, dtype=np.float32).reshape(-1)
    diff = of - gf
    denom = float(np.sum(gf * gf))
    if denom > 0:
        relL2 = float(np.sqrt(float(np.sum(diff * diff)) / denom))
    else:
        relL2 = float(np.max(np.abs(diff))) if diff.size else 0.0
    maxdiff = float(np.max(np.abs(diff))) if diff.size else 0.0
    return relL2, maxdiff


def check_shape_dtype_nan(out: Any, gold: Any) -> dict:
    """Return shape/dtype/NaN check results."""
    import numpy as np
    of = np.asarray(out)
    gf = np.asarray(gold)
    return {
        "shape_match": of.shape == gf.shape,
        "out_shape": list(of.shape),
        "gold_shape": list(gf.shape),
        "dtype_match": str(of.dtype) == str(gf.dtype),
        "out_dtype": str(of.dtype),
        "gold_dtype": str(gf.dtype),
        "out_has_nan_inf": bool(np.isnan(of).any() or np.isinf(of).any()),
        "gold_has_nan_inf": bool(np.isnan(gf).any() or np.isinf(gf).any()),
        "out_nan_count": int(np.isnan(of).sum()),
        "gold_nan_count": int(np.isnan(gf).sum()),
    }


def parity_check_module(captured_dir: Path, gold_dir: Path, module: str,
                        budget_relL2: float, budget_maxdiff: float) -> dict:
    """Compare captured vs gold for one module. Returns a parity-check result
    dict in the same shape as parity_check.py output."""
    result = {
        "module": module,
        "status": "SKIP",
        "relL2": None,
        "max_abs_diff": None,
        "budget_relL2": budget_relL2,
        "budget_max_diff": budget_maxdiff,
        "detail": "",
    }

    if not HAS_NUMPY:
        result["status"] = "SKIP"
        result["detail"] = "numpy not available"
        return result

    # Look for captured output for this module
    captured_candidates = [
        captured_dir / f"{module}_captured.npz",
        captured_dir / "captured_activations.npz",
    ]
    captured_path = None
    for c in captured_candidates:
        if c.is_file():
            captured_path = c
            break
    if captured_path is None:
        result["status"] = "SKIP"
        result["detail"] = f"no captured npz for module {module} in {captured_dir}"
        return result

    # Look for gold
    gold_candidates = [
        gold_dir / f"{module}.npz",
        gold_dir / f"{module}.npy",
        gold_dir / f"{module}.bin",
        gold_dir / f"{module}.gold",
    ]
    gold_path = None
    for c in gold_candidates:
        if c.is_file():
            gold_path = c
            break
    if gold_path is None:
        result["status"] = "SKIP"
        result["detail"] = f"no gold file for module {module} in {gold_dir}"
        return result

    # Load captured (if npz with multiple arrays, pick the first that matches
    # module prefix; else first array)
    import numpy as np
    try:
        if captured_path.suffix == ".npz":
            with np.load(str(captured_path)) as z:
                # prefer arrays whose key starts with module prefix
                pref_keys = [k for k in z.files if k.startswith(module + ".") or
                             k.startswith(module + "[") or k == module]
                key = pref_keys[0] if pref_keys else (z.files[0] if z.files else None)
                if key is None:
                    result["status"] = "SKIP"
                    result["detail"] = f"no arrays in captured npz {captured_path}"
                    return result
                out = z[key]
        else:
            out = np.load(str(captured_path)).astype(np.float32)
    except Exception as e:
        result["status"] = "ERROR"
        result["detail"] = f"failed to load captured {captured_path}: {e}"
        return result

    # Load gold
    try:
        if gold_path.suffix == ".npz":
            with np.load(str(gold_path)) as z:
                key = z.files[0] if z.files else None
                if key is None:
                    result["status"] = "SKIP"
                    result["detail"] = f"no arrays in gold npz {gold_path}"
                    return result
                gold = z[key]
        elif gold_path.suffix == ".npy":
            gold = np.load(str(gold_path)).astype(np.float32)
        else:
            gold = np.fromfile(str(gold_path), dtype=np.float32)
    except Exception as e:
        result["status"] = "ERROR"
        result["detail"] = f"failed to load gold {gold_path}: {e}"
        return result

    # Shape/dtype/NaN checks
    checks = check_shape_dtype_nan(out, gold)
    if not checks["shape_match"]:
        result["status"] = "FAIL"
        result["detail"] = (f"shape mismatch: out {checks['out_shape']} vs "
                            f"gold {checks['gold_shape']}")
        result.update(checks)
        return result

    if checks["out_has_nan_inf"]:
        result["status"] = "FAIL"
        result["detail"] = f"output has NaN/Inf ({checks['out_nan_count']} NaN)"
        result.update(checks)
        return result

    if checks["gold_has_nan_inf"]:
        result["detail"] = f"warning: gold has NaN/Inf ({checks['gold_nan_count']} NaN); "

    # relL2 / maxdiff
    relL2, maxdiff = compute_rel_l2(out, gold)
    ok = (relL2 <= budget_relL2 and maxdiff <= budget_maxdiff)
    result["status"] = "PASS" if ok else "FAIL"
    result["relL2"] = relL2
    result["max_abs_diff"] = maxdiff
    result["detail"] = (f"relL2={relL2:.6e} maxdiff={maxdiff:.6e} "
                        f"(budgets relL2<={budget_relL2:.2e} maxdiff<={budget_maxdiff:.2e})")
    result.update(checks)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compare ComfyUI gold probe outputs vs XPU outputs (relL2/maxdiff)")
    ap.add_argument("--captured", type=Path, required=True,
                    help="Directory with captured .npz files (from gold_probe.py)")
    ap.add_argument("--gold", type=Path, required=True,
                    help="Directory with gold .npz/.npy/.bin files (ComfyUI output)")
    ap.add_argument("--module", type=str, required=True,
                    help="Module name to check (qwen3vl_te, video_vae, ...)")
    ap.add_argument("--out", type=Path, default=None,
                    help="Output JSON report path (default stdout)")
    ap.add_argument("--budget-relL2", type=float, default=3.0e-3,
                    help="relL2 budget (default 3.0e-3)")
    ap.add_argument("--budget-maxdiff", type=float, default=2.0e-3,
                    help="max abs diff budget (default 2.0e-3)")
    args = ap.parse_args()

    result = parity_check_module(args.captured, args.gold, args.module,
                                 args.budget_relL2, args.budget_maxdiff)

    report = {
        "status": result["status"],
        "module": result["module"],
        "relL2": result["relL2"],
        "max_abs_diff": result["max_abs_diff"],
        "budget_relL2": result["budget_relL2"],
        "budget_max_diff": result["budget_max_diff"],
        "detail": result["detail"],
    }
    # include optional check fields if present
    for k in ("shape_match", "out_shape", "gold_shape", "dtype_match",
              "out_dtype", "gold_dtype", "out_has_nan_inf", "gold_has_nan_inf",
              "out_nan_count", "gold_nan_count"):
        if k in result:
            report[k] = result[k]

    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"Wrote {args.out}")
    else:
        print(text)
    sys.exit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
