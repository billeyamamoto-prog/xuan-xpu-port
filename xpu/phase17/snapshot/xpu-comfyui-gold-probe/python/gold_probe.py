#!/usr/bin/env python3
# gold_probe.py — ComfyUI MiniMax-H3 gold probe: capture intermediate activations
# from Qwen3-VL TE, video/audio VAE, DiT, sampler, AddGuide/Ref2VA via PyTorch
# forward hooks. Zero vendor modification; skips gracefully if ComfyUI/torch/GPU
# or any target module/weight is unavailable.
#
# Usage (on B70 / owner venv):
#   python3 python/gold_probe.py \
#       --prompt tests/fixtures/synthetic_prompt.txt \
#       --refs input/ref1.png input/ref2.png \
#       --frames 17 --resolution 544 --seed 20261215 \
#       --out build/gold_probe_out \
#       --modules qwen3vl_te,video_vae,audio_vae,dit,sampler,addguide_ref2va
#
# Outputs: build/gold_probe_out/<module>_captured.npz (+ .json summary)
# Compatible with xpu-validation-harness python/parity_check.py (npz -> .npy).
#
# Original code, Apache-2.0. Public information only; no private paths/keys/
# personal data; does not modify ComfyUI or owner environment.
# Not executed here (no ComfyUI / PyTorch / B70 in this environment).

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Add this package's python dir to path so probe_compat is importable when run
# standalone from the module root.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from probe_compat import (  # noqa: E402
    HAS_TORCH, HAS_NUMPY, HAS_COMFY, HAS_COMFY_SD, HAS_COMFY_MM,
    HAS_COMFY_SAMPLERS, HAS_COMFY_TE, HAS_COMFY_VAE,
    comfy_sd, comfy_model_management, comfy_samplers, comfy_text_encoders,
    comfy_vae, ensure_comfy_on_path, to_numpy, tensor_shape, tensor_dtype,
    is_finite, has_nan_inf, save_npz, save_json, save_safetensors,
    load_safetensors_tensors, capability_summary,
)

# ---------------------------------------------------------------------------
# Capture store
# ---------------------------------------------------------------------------

Captured = Dict[str, Any]  # name -> {"tensor": torch.Tensor|None, "numpy": np.ndarray|None,
                            #           "shape": tuple, "dtype": str, "finite": bool,
                            #           "nan_inf": bool, "hook_time_ms": float}


class CaptureStore:
    """Thread-unsafe store of captured activations keyed by hook name."""

    def __init__(self) -> None:
        self._data: Captured = {}
        self._order: List[str] = []

    def add(self, name: str, tensor: Any) -> None:
        t_np = to_numpy(tensor) if HAS_TORCH and tensor is not None else None
        entry = {
            "tensor": tensor,          # raw torch tensor (may be None)
            "numpy": t_np,             # numpy array (may be None)
            "shape": tensor_shape(tensor),
            "dtype": tensor_dtype(tensor),
            "finite": is_finite(tensor) if HAS_TORCH and tensor is not None else True,
            "nan_inf": has_nan_inf(tensor) if HAS_TORCH and tensor is not None else False,
            "hook_time_ms": 0.0,
        }
        self._data[name] = entry
        if name not in self._order:
            self._order.append(name)

    def get(self, name: str) -> Optional[dict]:
        return self._data.get(name)

    def names(self) -> List[str]:
        return list(self._order)

    def as_dict(self) -> Captured:
        return dict(self._data)

    def summary(self) -> dict:
        return {
            name: {
                "shape": entry["shape"],
                "dtype": entry["dtype"],
                "finite": entry["finite"],
                "nan_inf": entry["nan_inf"],
            }
            for name, entry in self._data.items()
        }


# ---------------------------------------------------------------------------
# Hook helpers
# ---------------------------------------------------------------------------

def _make_hook(store: CaptureStore, name: str) -> Callable:
    """Build a forward-hook callable that stores output under `name`."""

    def hook(module, inputs, output):
        t0 = time.perf_counter()
        # output may be a tensor, tuple/list of tensors, or dict
        if isinstance(output, (tuple, list)):
            for i, o in enumerate(output):
                store.add(f"{name}[{i}]", o)
        elif isinstance(output, dict):
            for k, v in output.items():
                store.add(f"{name}.{k}", v)
        else:
            store.add(name, output)
        dt = (time.perf_counter() - t0) * 1000.0
        entry = store.get(name) or {}
        entry["hook_time_ms"] = dt

    return hook


def _find_attr(obj: Any, paths: List[str]) -> Optional[Any]:
    """Try each dotted attribute path on obj; return first match or None."""
    for p in paths:
        try:
            cur = obj
            for part in p.split("."):
                cur = getattr(cur, part)
            return cur
        except Exception:
            continue
    return None


def _register_hooks_on_module(store: CaptureStore, module: Any, prefix: str,
                              max_depth: int = 3, depth: int = 0,
                              registered: Optional[set] = None) -> int:
    """Recursively register forward hooks on leaf modules under `module`.
    Returns number of hooks registered."""
    if registered is None:
        registered = set()
    if depth > max_depth or module is None:
        return 0
    mod_id = id(module)
    if mod_id in registered:
        return 0
    registered.add(mod_id)

    count = 0
    # Hook this module if it has parameters or children we want to observe
    try:
        has_params = any(True for _ in module.parameters(recurse=False))
    except Exception:
        has_params = False
    if has_params:
        try:
            module.register_forward_hook(_make_hook(store, f"{prefix}.{module.__class__.__name__}"))
            count += 1
        except Exception:
            pass
    # Recurse into children
    try:
        for name, child in module.named_children():
            count += _register_hooks_on_module(
                store, child, f"{prefix}.{name}", max_depth, depth + 1, registered)
    except Exception:
        pass
    return count


def register_hook_on_attr(store: CaptureStore, obj: Any, attr_paths: List[str],
                          prefix: str) -> Optional[Any]:
    """Find the first existing attribute (dotted path) on obj and register a
    forward hook on it if it's an nn.Module. Returns the module or None."""
    target = _find_attr(obj, attr_paths)
    if target is None:
        return None
    if HAS_TORCH and hasattr(target, "register_forward_hook"):
        try:
            target.register_forward_hook(_make_hook(store, prefix))
            return target
        except Exception:
            return target
    return target


# ---------------------------------------------------------------------------
# Qwen3-VL text encoder capture
# ---------------------------------------------------------------------------

def capture_qwen3vl_te(store: CaptureStore, clip_model: Any) -> dict:
    """Hook Qwen3-VL text encoder internals (hidden states per layer, norms,
    q/k/v projections, MLP). Returns dict of hooked module paths."""
    hooked: dict = {}
    if clip_model is None:
        return hooked
    # Common ComfyUI CLIP attribute layouts for the underlying transformer:
    candidates = [
        "cond_stage_model",          # comfy CLIP wrapper
        "transformer",               # some wrappers
        "model",                     # inner HF-like model
        "text_model",                # HF CLIPTextModel
        "encoder",                   # encoder stack
    ]
    base = _find_attr(clip_model, candidates)
    if base is None:
        return hooked

    # Hook the embedding layer
    for emb_path in ["embeddings", "embed_tokens", "word_embeddings", "tok_embeddings"]:
        emb = _find_attr(base, [emb_path])
        if emb is not None and HAS_TORCH and hasattr(emb, "register_forward_hook"):
            try:
                emb.register_forward_hook(_make_hook(store, f"qwen3vl_te.{emb_path}"))
                hooked[emb_path] = str(emb.__class__.__name__)
            except Exception:
                pass
            break

    # Hook transformer layers (bounded depth to avoid runaway)
    count = _register_hooks_on_module(store, base, "qwen3vl_te", max_depth=4)
    hooked["layers_registered"] = count
    return hooked


# ---------------------------------------------------------------------------
# Conditioning / token_refiner / condition_proj / patch_embed / AdaLN capture
# ---------------------------------------------------------------------------

def capture_conditioning(store: CaptureStore, cond_obj: Any) -> dict:
    """Hook Ref2VA condition_proj / token_refiner / patch_embed / AdaLN tables."""
    hooked: dict = {}
    if cond_obj is None:
        return hooked

    paths = {
        "condition_proj": ["condition_proj", "cond_proj", "context_embedder"],
        "token_refiner": ["token_refiner", "refiner", "refiner_blocks"],
        "patch_embed": ["patch_embed", "patch_embedding", "img_embedding"],
        "adaln": ["adaln", "adaLN", "ada_layer_norm", "adaln_table"],
    }
    for key, cand in paths.items():
        target = _find_attr(cond_obj, cand)
        if target is None:
            continue
        if HAS_TORCH and hasattr(target, "register_forward_hook"):
            try:
                target.register_forward_hook(_make_hook(store, f"cond.{key}"))
                hooked[key] = str(target.__class__.__name__)
            except Exception:
                hooked[key] = f"found (no hook): {type(target).__name__}"
        else:
            hooked[key] = f"found (not nn.Module): {type(target).__name__}"
    return hooked


# ---------------------------------------------------------------------------
# Video VAE capture
# ---------------------------------------------------------------------------

def capture_video_vae(store: CaptureStore, vae: Any) -> dict:
    """Hook video VAE encoder/decoder internals (conv_in, norm/conv per level,
    quant_conv, post_quant_conv, x_embedder, transformer blocks, proj_out)."""
    hooked: dict = {}
    if vae is None:
        return hooked

    # Try to find encoder and decoder submodules
    for sub_name, sub_cands in {
        "vae_encoder": ["encoder", "video_encoder", "encode"],
        "vae_decoder": ["decoder", "video_decoder", "decode"],
    }.items():
        sub = _find_attr(vae, sub_cands)
        if sub is None:
            continue
        cnt = _register_hooks_on_module(store, sub, f"video_vae.{sub_name}", max_depth=4)
        hooked[sub_name] = f"{cnt} hooks"
        # Also hook named conv/norm layers directly if visible
        for layer_name in ["conv_in", "norm_out", "conv_out", "quant_conv",
                           "post_quant_conv", "x_embedder", "final_norm",
                           "proj_out"]:
            layer = _find_attr(sub, [layer_name])
            if layer is not None and HAS_TORCH and hasattr(layer, "register_forward_hook"):
                try:
                    layer.register_forward_hook(
                        _make_hook(store, f"video_vae.{sub_name}.{layer_name}"))
                    hooked[f"{sub_name}.{layer_name}"] = str(layer.__class__.__name__)
                except Exception:
                    pass
    return hooked


# ---------------------------------------------------------------------------
# Audio VAE capture
# ---------------------------------------------------------------------------

def capture_audio_vae(store: CaptureStore, vae: Any) -> dict:
    """Hook audio VAE (dec_in_proj, conv_pre, upsample conv_transpose1d,
    resblocks, up_filter/down_filter)."""
    hooked: dict = {}
    if vae is None:
        return hooked

    for layer_name in ["dec_in_proj", "conv_pre", "up", "upsample",
                       "resblock", "ampblock", "up_filter", "down_filter",
                       "conv_post"]:
        layer = _find_attr(vae, [layer_name])
        if layer is None:
            continue
        if HAS_TORCH and hasattr(layer, "register_forward_hook"):
            try:
                layer.register_forward_hook(
                    _make_hook(store, f"audio_vae.{layer_name}"))
                hooked[layer_name] = str(layer.__class__.__name__)
            except Exception:
                hooked[layer_name] = f"found (no hook): {type(layer).__name__}"
        else:
            hooked[layer_name] = f"found (not nn.Module): {type(layer).__name__}"
    return hooked


# ---------------------------------------------------------------------------
# DiT / diffusion model capture
# ---------------------------------------------------------------------------

def capture_dit(store: CaptureStore, dit_model: Any) -> dict:
    """Hook DiT transformer blocks (attention q/k/v/out, MLP, AdaLN, final
    layer). Returns hooked paths."""
    hooked: dict = {}
    if dit_model is None:
        return hooked

    base = _find_attr(dit_model, ["transformer", "dit", "model", "diffusion_model"])
    if base is None:
        base = dit_model

    cnt = _register_hooks_on_module(store, base, "dit", max_depth=4)
    hooked["transformer_hooks"] = cnt

    # Hook attention projections by name if visible
    for attn_name in ["qkv", "q_proj", "k_proj", "v_proj", "out_proj",
                      "attention", "attn"]:
        layer = _find_attr(base, [attn_name])
        if layer is not None and HAS_TORCH and hasattr(layer, "register_forward_hook"):
            try:
                layer.register_forward_hook(
                    _make_hook(store, f"dit.{attn_name}"))
                hooked[attn_name] = str(layer.__class__.__name__)
            except Exception:
                pass
    return hooked


# ---------------------------------------------------------------------------
# Sampler capture (sigmas, intermediate latent)
# ---------------------------------------------------------------------------

def capture_sampler(store: CaptureStore, sampler_obj: Any) -> dict:
    """Hook sampler internals (sigmas, intermediate latent per step)."""
    hooked: dict = {}
    if sampler_obj is None:
        return hooked

    for attr in ["sigmas", "sigma_schedule", "timesteps"]:
        try:
            val = getattr(sampler_obj, attr)
            store.add(f"sampler.{attr}", val)
            hooked[attr] = f"captured ({type(val).__name__})"
        except Exception:
            continue

    # If it's a callable sample function, wrap it
    if callable(sampler_obj):
        hooked["sampler_callable"] = type(sampler_obj).__name__
    return hooked


# ---------------------------------------------------------------------------
# AddGuide / Ref2VA packed layout capture
# ---------------------------------------------------------------------------

def capture_addguide_ref2va(store: CaptureStore, obj: Any) -> dict:
    """Hook AddGuide/Ref2VA packed layout / cond rows / mask reinject."""
    hooked: dict = {}
    if obj is None:
        return hooked

    for attr in ["packed_layout", "cond_rows", "cond_segments", "mask",
                 "reinject", "addguide", "control_hint"]:
        target = _find_attr(obj, [attr])
        if target is None:
            continue
        if HAS_TORCH and hasattr(target, "register_forward_hook"):
            try:
                target.register_forward_hook(
                    _make_hook(store, f"addguide_ref2va.{attr}"))
                hooked[attr] = str(target.__class__.__name__)
            except Exception:
                hooked[attr] = f"found (no hook): {type(target).__name__}"
        else:
            store.add(f"addguide_ref2va.{attr}", target)
            hooked[attr] = f"captured ({type(target).__name__})"
    return hooked


# ---------------------------------------------------------------------------
# ComfyUI model loading (guarded)
# ---------------------------------------------------------------------------

def load_clip_minimax(model_path: Path) -> Tuple[Optional[Any], Optional[Any]]:
    """Load a MiniMax CLIP (Qwen3-VL) via comfy.sd.load_clip. Returns (clip, error)."""
    if not HAS_COMFY_SD or not HAS_TORCH:
        return None, "comfy.sd or torch unavailable"
    try:
        CLIPType = getattr(comfy_sd, "CLIPType", None)
        clip = comfy_sd.load_clip(
            ckpt_paths=[str(model_path)],
            clip_type=(CLIPType.MINIMAX if CLIPType else None),
        )
        return clip, None
    except TypeError:
        # Older ComfyUI: load_clip(ckpt_paths, embedding_path, clip_type=...)
        try:
            clip = comfy_sd.load_clip(ckpt_paths=[str(model_path)])
            return clip, None
        except Exception as e:
            return None, str(e)
    except Exception as e:
        return None, str(e)


def load_checkpoint(ckpt_path: Path) -> Tuple[Optional[Any], Optional[Any]]:
    """Load a ComfyUI checkpoint (DI + VAE + CLIP). Returns (ckpt, error)."""
    if not HAS_COMFY_SD:
        return None, "comfy.sd unavailable"
    try:
        ckpt = comfy_sd.load_checkpoint(ckpt_path)
        return ckpt, None
    except Exception as e:
        return None, str(e)


def load_vae(vae_path: Path) -> Tuple[Optional[Any], Optional[Any]]:
    """Load a ComfyUI VAE. Returns (vae, error)."""
    if not HAS_COMFY_VAE:
        return None, "comfy.vae unavailable"
    try:
        # VAELoader-like: comfy.vae.VAELoader or vae.sdvae
        vae_cls = getattr(comfy_vae, "VAELoader", None) or getattr(comfy_vae, "SDVAE", None)
        if vae_cls is not None:
            vae = vae_cls()
            try:
                vae.load_sd(str(vae_path))
            except Exception:
                vae = vae_cls(vae_path)
            return vae, None
        # fallback: try comfy.sd VAE
        ckpt, err = load_checkpoint(vae_path)
        if ckpt is not None:
            return ckpt[2] if len(ckpt) > 2 else None, err
        return None, err or "no VAE loader found"
    except Exception as e:
        return None, str(e)


# ---------------------------------------------------------------------------
# Input preparation (guarded)
# ---------------------------------------------------------------------------

def load_rgb_image_f32(path: Path) -> Any:
    """Load an RGB image as torch float32 [1, H, W, 3] in [0, 1]. Returns None
    if PIL/torch unavailable or file missing."""
    if not HAS_PIL or not HAS_TORCH or not path.is_file():
        return None
    try:
        from PIL import Image as _Image, ImageOps as _ImageOps
        with _Image.open(path) as im:
            rgb = _ImageOps.exif_transpose(im).convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0).contiguous()
    except Exception:
        return None


def tokenize_prompt(clip: Any, prompt: str, refs: List[Path]) -> Optional[dict]:
    """Tokenize a prompt via ComfyUI CLIP. Returns tokens dict or None."""
    if clip is None or HAS_COMFY_SD is False:
        return None
    try:
        ref_tensors = [load_rgb_image_f32(r) for r in refs if r.is_file()]
        ref_items = [{"type": "image", "data": r} for r in ref_tensors if r is not None]
        tokens = clip.tokenize(prompt, minimax_ref_items=ref_items)
        return tokens
    except TypeError:
        try:
            return clip.tokenize(prompt)
        except Exception:
            return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Main probe runner
# ---------------------------------------------------------------------------

class ProbeConfig:
    def __init__(self) -> None:
        self.prompt: Optional[str] = None
        self.prompt_file: Optional[Path] = None
        self.refs: List[Path] = []
        self.frames: int = 17
        self.resolution: int = 544
        self.seed: int = 20261215
        self.out_dir: Path = Path("build/gold_probe_out")
        self.modules: List[str] = [
            "qwen3vl_te", "conditioning", "video_vae", "audio_vae",
            "dit", "sampler", "addguide_ref2va",
        ]
        self.clip_model_path: Optional[Path] = None
        self.video_vae_path: Optional[Path] = None
        self.audio_vae_path: Optional[Path] = None
        self.dit_model_path: Optional[Path] = None
        self.save_safetensors: bool = False
        self.save_json_summary: bool = True


def run_probe(cfg: ProbeConfig) -> dict:
    """Run the gold probe. Returns a result dict (status, detail, captured)."""
    result = {
        "status": "SKIP",
        "detail": "",
        "capabilities": capability_summary(),
        "hooked": {},
        "captured_summary": {},
        "outputs": [],
    }

    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    # --- Capability pre-check ---
    if not HAS_TORCH:
        result["status"] = "SKIP"
        result["detail"] = "torch not installed; cannot run ComfyUI gold probe"
        return result
    if not HAS_NUMPY:
        result["status"] = "SKIP"
        result["detail"] = "numpy not installed; cannot export captured data"
        return result
    if not HAS_COMFY:
        # Try adding ComfyUI root to path
        ensure_comfy_on_path()
        if not HAS_COMFY:
            result["status"] = "SKIP"
            result["detail"] = "ComfyUI not importable (set H3_COMFY_ROOT or install ComfyUI)"
            return result

    store = CaptureStore()
    result["captured_store"] = store

    # --- Load models (guarded, skip individually) ---
    clip = None
    clip_err = None
    if "qwen3vl_te" in cfg.modules or "conditioning" in cfg.modules:
        if cfg.clip_model_path and cfg.clip_model_path.is_file():
            clip, clip_err = load_clip_minimax(cfg.clip_model_path)
        else:
            clip_err = "clip model path not provided or not found"

    vae_video = None
    vae_video_err = None
    if "video_vae" in cfg.modules:
        if cfg.video_vae_path and cfg.video_vae_path.is_file():
            vae_video, vae_video_err = load_vae(cfg.video_vae_path)
        else:
            vae_video_err = "video VAE path not provided or not found"

    vae_audio = None
    vae_audio_err = None
    if "audio_vae" in cfg.modules:
        if cfg.audio_vae_path and cfg.audio_vae_path.is_file():
            vae_audio, vae_audio_err = load_vae(cfg.audio_vae_path)
        else:
            vae_audio_err = "audio VAE path not provided or not found"

    dit = None
    dit_err = None
    if "dit" in cfg.modules or "sampler" in cfg.modules:
        if cfg.dit_model_path and cfg.dit_model_path.is_file():
            # Try loading as full checkpoint (contains DI + VAE + CLIP)
            ckpt, ckpt_err = load_checkpoint(cfg.dit_model_path)
            if ckpt is not None:
                # ComfyUI load_checkpoint returns (model, clip, vae, ...)
                if isinstance(ckpt, (tuple, list)) and len(ckpt) >= 1:
                    dit = ckpt[0]
                else:
                    dit = ckpt
            else:
                dit_err = ckpt_err or "checkpoint load failed"
        else:
            dit_err = "DiT model path not provided or not found"

    # --- Register hooks ---
    hooked = {}

    if clip is not None and "qwen3vl_te" in cfg.modules:
        hooked["qwen3vl_te"] = capture_qwen3vl_te(store, clip)
    if clip is not None and "conditioning" in cfg.modules:
        # cond_stage_model holds condition_proj / token_refiner / etc.
        cond_stage = _find_attr(clip, ["cond_stage_model"])
        hooked["conditioning"] = capture_conditioning(store, cond_stage or clip)

    if vae_video is not None and "video_vae" in cfg.modules:
        hooked["video_vae"] = capture_video_vae(store, vae_video)

    if vae_audio is not None and "audio_vae" in cfg.modules:
        hooked["audio_vae"] = capture_audio_vae(store, vae_audio)

    if dit is not None and "dit" in cfg.modules:
        hooked["dit"] = capture_dit(store, dit)

    if dit is not None and "sampler" in cfg.modules:
        hooked["sampler"] = capture_sampler(store, dit)

    # AddGuide/Ref2VA: hook on the DiT or cond assembler if present
    addguide_obj = _find_attr(dit, ["addguide", "ref2va", "controlnet",
                                    "packed_layout", "cond_assembler"])
    if addguide_obj is not None and "addguide_ref2va" in cfg.modules:
        hooked["addguide_ref2va"] = capture_addguide_ref2va(store, addguide_obj)

    result["hooked"] = hooked

    # --- Run forward pass (guarded) ---
    forward_ok = False
    if clip is not None and cfg.prompt:
        try:
            tokens = tokenize_prompt(clip, cfg.prompt, cfg.refs)
            if tokens is not None:
                # encode_from_tokens_scheduled returns list of (cond, cond_dict)
                cond = clip.encode_from_tokens_scheduled(tokens)
                forward_ok = True
                # capture text_embeds from cond
                try:
                    raw_te = cond[0][0]
                    if hasattr(raw_te, "detach"):
                        store.add("qwen3vl_te.text_embeds", raw_te)
                except Exception:
                    pass
        except Exception as e:
            result["detail"] += f" forward pass skipped: {e}; "

    # --- Export captured data ---
    captured = store.as_dict()
    result["captured_summary"] = store.summary()

    # Save npz (numpy arrays only)
    npz_arrays = {}
    for name, entry in captured.items():
        if entry["numpy"] is not None:
            npz_arrays[name] = entry["numpy"]
    if npz_arrays:
        npz_path = cfg.out_dir / "captured_activations.npz"
        if save_npz(npz_path, npz_arrays):
            result["outputs"].append(str(npz_path))

    # Also save per-module npz files for parity_check compatibility
    for module_name in ["qwen3vl_te", "conditioning", "video_vae", "audio_vae",
                         "dit", "sampler", "addguide_ref2va"]:
        mod_arrays = {}
        for name, entry in captured.items():
            if name.startswith(module_name + ".") or name.startswith(module_name + "[") or name == module_name:
                if entry["numpy"] is not None:
                    mod_arrays[name] = entry["numpy"]
        if mod_arrays:
            mod_npz = cfg.out_dir / f"{module_name}_captured.npz"
            if save_npz(mod_npz, mod_arrays):
                result["outputs"].append(str(mod_npz))

    # Save JSON summary
    if cfg.save_json_summary:
        summary_path = cfg.out_dir / "probe_summary.json"
        summary = {
            "status": result["status"],
            "detail": result["detail"],
            "capabilities": result["capabilities"],
            "hooked": result["hooked"],
            "captured_summary": result["captured_summary"],
            "config": {
                "prompt": cfg.prompt,
                "frames": cfg.frames,
                "resolution": cfg.resolution,
                "seed": cfg.seed,
                "modules": cfg.modules,
            },
            "errors": {
                "clip": clip_err,
                "video_vae": vae_video_err,
                "audio_vae": vae_audio_err,
                "dit": dit_err,
            },
            "outputs": result["outputs"],
        }
        if save_json(summary_path, summary):
            result["outputs"].append(str(summary_path))

    # Optionally save safetensors
    if cfg.save_safetensors and HAS_SAFETENSORS:
        st_tensors = {}
        for name, entry in captured.items():
            if entry["tensor"] is not None and HAS_TORCH:
                st_tensors[name.replace("/", "_").replace(".", "_")] = entry["tensor"]
        if st_tensors:
            st_path = cfg.out_dir / "captured_activations.safetensors"
            if save_safetensors(st_path, st_tensors,
                                metadata={"seed": str(cfg.seed),
                                          "frames": str(cfg.frames),
                                          "resolution": str(cfg.resolution)}):
                result["outputs"].append(str(st_path))

    result["status"] = "PASS" if forward_ok or captured else "SKIP"
    if not result["detail"]:
        result["detail"] = f"captured {len(captured)} activations; {len(result['outputs'])} output file(s)"
    return result


def main() -> None:
    ap = argparse.ArgumentParser(
        description="ComfyUI MiniMax-H3 gold probe (capture intermediate activations)")
    ap.add_argument("--prompt", type=str, default=None,
                    help="Prompt text (inline)")
    ap.add_argument("--prompt-file", type=Path, default=None,
                    help="Path to prompt text file")
    ap.add_argument("--refs", type=Path, nargs="*", default=[],
                    help="Reference image/video paths")
    ap.add_argument("--frames", type=int, default=17,
                    help="Number of frames (default 17)")
    ap.add_argument("--resolution", type=int, default=544,
                    help="Resolution (default 544)")
    ap.add_argument("--seed", type=int, default=20261215,
                    help="Random seed (default 20261215)")
    ap.add_argument("--out", type=Path, default=Path("build/gold_probe_out"),
                    help="Output directory (default build/gold_probe_out)")
    ap.add_argument("--modules", type=str,
                    default="qwen3vl_te,conditioning,video_vae,audio_vae,dit,sampler,addguide_ref2va",
                    help="Comma-separated modules to probe")
    ap.add_argument("--clip-model", type=Path, default=None,
                    help="Qwen3-VL CLIP safetensors path")
    ap.add_argument("--video-vae", type=Path, default=None,
                    help="Video VAE safetensors path")
    ap.add_argument("--audio-vae", type=Path, default=None,
                    help="Audio VAE safetensors path")
    ap.add_argument("--dit-model", type=Path, default=None,
                    help="DiT/checkpoint safetensors path")
    ap.add_argument("--save-safetensors", action="store_true",
                    help="Also export captured activations to safetensors")
    ap.add_argument("--no-json-summary", action="store_true",
                    help="Skip writing probe_summary.json")
    args = ap.parse_args()

    # Read prompt
    prompt = args.prompt
    if args.prompt_file and args.prompt_file.is_file():
        prompt = args.prompt_file.read_text(encoding="utf-8")
    elif not prompt:
        prompt = "A cinematic video of a golden retriever running through a sunlit meadow."

    cfg = ProbeConfig()
    cfg.prompt = prompt
    cfg.refs = args.refs
    cfg.frames = args.frames
    cfg.resolution = args.resolution
    cfg.seed = args.seed
    cfg.out_dir = args.out
    cfg.modules = [m.strip() for m in args.modules.split(",") if m.strip()]
    cfg.clip_model_path = args.clip_model
    cfg.video_vae_path = args.video_vae
    cfg.audio_vae_path = args.audio_vae
    cfg.dit_model_path = args.dit_model
    cfg.save_safetensors = args.save_safetensors
    cfg.save_json_summary = not args.no_json_summary

    result = run_probe(cfg)
    print(json.dumps({
        "status": result["status"],
        "detail": result["detail"],
        "capabilities": result["capabilities"],
        "hooked": result["hooked"],
        "captured_summary": result["captured_summary"],
        "outputs": result["outputs"],
    }, indent=2))
    sys.exit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
