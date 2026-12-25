#!/usr/bin/env python3
# probe_compat.py — safe import / capability shims for the ComfyUI gold probe.
#
# Wraps optional imports (torch, comfy, safetensors, numpy) so the probe never
# crashes on a host without ComfyUI / PyTorch / a GPU. Every symbol is guarded;
# callers check HAS_* flags before use. No GPU calls, no vendor modification,
# no private paths/keys/personal data.
#
# Original code, Apache-2.0. Public information only.
# Not executed here (no ComfyUI / PyTorch / B70 in this environment).

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any, Optional


def _try_import(name: str) -> Optional[Any]:
    """Import a module by name; return None if unavailable (no exception raised)."""
    try:
        return importlib.import_module(name)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Core optional dependencies
# ---------------------------------------------------------------------------

torch = _try_import("torch")
HAS_TORCH = torch is not None

np = _try_import("numpy")
HAS_NUMPY = np is not None

safetensors = _try_import("safetensors")
HAS_SAFETENSORS = safetensors is not None
safe_open = _try_import("safetensors.safe_open")
save_file = _try_import("safetensors.torch.save_file")

PIL = _try_import("PIL")
Image = getattr(PIL, "Image", None) if PIL else None
ImageOps = getattr(PIL, "ImageOps", None) if PIL else None
HAS_PIL = PIL is not None and Image is not None

# ---------------------------------------------------------------------------
# ComfyUI (optional; only present on B70 / owner venv)
# ---------------------------------------------------------------------------

comfy = _try_import("comfy")
HAS_COMFY = comfy is not None

# Resolve ComfyUI root from env or default, inserted into sys.path lazily.
COMFY_ROOT_ENV = "H3_COMFY_ROOT"
DEFAULT_COMFY_ROOT = os.path.expanduser("~/ComfyUI")


def resolve_comfy_root() -> Path:
    """Return the ComfyUI root path (env H3_COMFY_ROOT or ~/ComfyUI)."""
    return Path(os.environ.get(COMFY_ROOT_ENV, DEFAULT_COMFY_ROOT))


def ensure_comfy_on_path() -> bool:
    """Add ComfyUI root to sys.path if present; return True if ComfyUI importable."""
    if HAS_COMFY:
        return True
    root = resolve_comfy_root()
    if root.is_dir() and str(root) not in sys.path:
        sys.path.insert(0, str(root))
    # re-attempt import
    global comfy, HAS_COMFY
    comfy = _try_import("comfy")
    HAS_COMFY = comfy is not None
    return HAS_COMFY


# ---------------------------------------------------------------------------
# ComfyUI sub-modules (guarded)
# ---------------------------------------------------------------------------

def _sub(attr_path: str) -> Optional[Any]:
    """Import comfy.<attr_path> lazily; return None if unavailable."""
    if not HAS_COMFY:
        return None
    try:
        mod = comfy
        for part in attr_path.split("."):
            mod = getattr(mod, part)
        return mod
    except Exception:
        return None


comfy_sd = _sub("sd")                      # comfy.sd  (load_clip, CLIPType, load_checkpoint)
comfy_model_management = _sub("model_management")  # comfy.model_management
comfy_samplers = _sub("samplers")          # comfy.samplers
comfy_text_encoders = _sub("text_encoders")        # comfy.text_encoders
comfy_vae = _sub("vae")                    # comfy.vae

HAS_COMFY_SD = comfy_sd is not None
HAS_COMFY_MM = comfy_model_management is not None
HAS_COMFY_SAMPLERS = comfy_samplers is not None
HAS_COMFY_TE = comfy_text_encoders is not None
HAS_COMFY_VAE = comfy_vae is not None


# ---------------------------------------------------------------------------
# Tensor -> numpy helpers (guarded)
# ---------------------------------------------------------------------------

def to_numpy(t: Any) -> Any:
    """Convert a torch.Tensor to a numpy array (CPU, float32). Returns None if
    torch is unavailable or t is not a tensor."""
    if not HAS_TORCH or t is None:
        return None
    try:
        if hasattr(t, "detach"):
            t = t.detach()
        if hasattr(t, "cpu"):
            t = t.cpu()
        return t.numpy()
    except Exception:
        return None


def tensor_shape(t: Any) -> Optional[tuple]:
    if t is None:
        return None
    try:
        return tuple(t.shape)
    except Exception:
        return None


def tensor_dtype(t: Any) -> Optional[str]:
    if t is None:
        return None
    try:
        return str(t.dtype)
    except Exception:
        return None


def is_finite(t: Any) -> bool:
    if not HAS_TORCH or t is None:
        return True
    try:
        return bool(torch.isfinite(t).all().item())
    except Exception:
        return True


def has_nan_inf(t: Any) -> bool:
    if not HAS_TORCH or t is None:
        return False
    try:
        return bool((~torch.isfinite(t)).any().item())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Safetensors I/O helpers (guarded)
# ---------------------------------------------------------------------------

def load_safetensors_tensors(path: Path) -> dict:
    """Load all tensors from a safetensors file into {name: torch.Tensor}."""
    result = {}
    if not HAS_SAFETENSORS or not safe_open or not path.is_file():
        return result
    try:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for key in f.keys():
                try:
                    result[key] = f.get_tensor(key)
                except Exception:
                    continue
    except Exception:
        pass
    return result


def save_safetensors(path: Path, tensors: dict, metadata: Optional[dict] = None) -> bool:
    """Save {name: torch.Tensor} to a safetensors file. Returns True on success."""
    if not HAS_SAFETENSORS or not save_file:
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata=metadata or {})
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# npz / json I/O helpers (guarded)
# ---------------------------------------------------------------------------

def save_npz(path: Path, arrays: dict) -> bool:
    """Save {name: numpy array} to an .npz file."""
    if not HAS_NUMPY:
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(path), **arrays)
        return True
    except Exception:
        return False


def load_npz(path: Path) -> dict:
    """Load an .npz file into {name: numpy array}."""
    result = {}
    if not HAS_NUMPY or not path.is_file():
        return result
    try:
        with np.load(str(path)) as z:
            for key in z.files:
                result[key] = z[key]
    except Exception:
        pass
    return result


def save_json(path: Path, obj: Any) -> bool:
    """Save a JSON-serializable object to a file."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(__import__("json").dumps(obj, indent=2))
        return True
    except Exception:
        return False


def load_json(path: Path) -> Any:
    """Load a JSON file; return None on failure."""
    if not path.is_file():
        return None
    try:
        return __import__("json").loads(path.read_text())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Capability summary (for logging / README generation)
# ---------------------------------------------------------------------------

def capability_summary() -> dict:
    return {
        "torch": HAS_TORCH,
        "numpy": HAS_NUMPY,
        "safetensors": HAS_SAFETENSORS,
        "PIL": HAS_PIL,
        "comfy": HAS_COMFY,
        "comfy_sd": HAS_COMFY_SD,
        "comfy_model_management": HAS_COMFY_MM,
        "comfy_samplers": HAS_COMFY_SAMPLERS,
        "comfy_text_encoders": HAS_COMFY_TE,
        "comfy_vae": HAS_COMFY_VAE,
        "comfy_root": str(resolve_comfy_root()),
        "comfy_root_exists": resolve_comfy_root().is_dir(),
    }
