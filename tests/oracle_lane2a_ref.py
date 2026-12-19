#!/usr/bin/env python3
"""Generate PyTorch/ComfyUI reference outputs on R9700 for Phase 2 Wave 2 Lane 2A:
  - Stage C: 3D Latent Upscaler BF16 (544p [1,24,37,34,60] -> 1088p [1,24,37,68,120])
  - Stage D: ViT3D Video VAE (FP16 & INT8_CONVROT) on real 544p & 1088p final latents
"""
import gc
import os
import sys
import time
from pathlib import Path

COMFY_ROOT = os.environ.get("H3_COMFY_ROOT", os.path.expanduser("~/ComfyUI"))
if COMFY_ROOT not in sys.path:
    sys.path.insert(0, COMFY_ROOT)

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import comfy.model_management as comfy_mm
import comfy.ops
import comfy.sd
import comfy.utils
from comfy.ldm.minimax.latent_upscaler import MiniMaxH3LatentUpscaler

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
MODELS_DIR = Path(os.environ.get("H3_MODELS_DIR", os.path.expanduser("~/ComfyUI/models")))

UPSCALER_PATH = MODELS_DIR / "latent_upscale_models/minimax_h3_latent_upscaler_3d_bf16.safetensors"
VAE_FP16_PATH = MODELS_DIR / "vae/minimax_h3_video_vae_fp16.safetensors"
VAE_INT8_PATH = MODELS_DIR / "vae/minimax_h3_video_vae_int8_convrot.safetensors"

LATENT_544P = BUILD_DIR / "latent_544p_s20261215_final.safetensors"
LATENT_1088P = BUILD_DIR / "latent_1088p_s20261215_final.safetensors"

KEYFRAMES_1BASED = [1, 30, 62, 93, 120]


def free_gpu() -> None:
    comfy_mm.unload_all_models()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    comfy_mm.soft_empty_cache(True)


def load_video_latent(path: Path) -> torch.Tensor:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        key = "video_latent" if "video_latent" in f.keys() else "video"
        z = f.get_tensor(key).to(torch.float32).contiguous()
    assert torch.isfinite(z).all(), f"Non-finite input latent in {path}"
    return z


def run_stage_c_ref(z_544p: torch.Tensor) -> None:
    print("=== [Stage C Oracle] 3D Latent Upscaler BF16 (544p -> 1088p) ===", flush=True)
    free_gpu()
    dev = torch.device("cuda:0")
    sd = comfy.utils.load_torch_file(str(UPSCALER_PATH))
    in_blocks = len({k.split(".")[1] for k in sd if k.startswith("in_blocks.") and ".in_layers." in k})
    out_blocks = len({k.split(".")[1] for k in sd if k.startswith("out_blocks.") and ".in_layers." in k})
    model = MiniMaxH3LatentUpscaler(
        in_channels=sd["conv_in.weight"].shape[1],
        channels=sd["conv_in.weight"].shape[0],
        in_blocks=in_blocks,
        out_blocks=out_blocks,
        temporal_kernel=sd["in_blocks.1.dwconv.weight"].shape[2],
        dtype=torch.bfloat16,
        device="cpu",
        operations=comfy.ops.disable_weight_init,
    )
    m, u = model.load_state_dict(sd, strict=True)
    assert not m and not u
    model.eval().to(device=dev, dtype=torch.bfloat16)
    del sd

    target_size = (int(z_544p.shape[2]), int(z_544p.shape[3]) * 2, int(z_544p.shape[4]) * 2)
    with torch.inference_mode():
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        out_bf16 = model(z_544p.to(device=dev, dtype=torch.bfloat16), target_size)
        torch.cuda.synchronize(dev)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        peak_mib = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)

        # 2 warm runs
        warm_times = []
        for _ in range(2):
            torch.cuda.synchronize(dev)
            tw0 = time.perf_counter()
            out_bf16 = model(z_544p.to(device=dev, dtype=torch.bfloat16), target_size)
            torch.cuda.synchronize(dev)
            warm_times.append((time.perf_counter() - tw0) * 1000.0)

        out_f32 = out_bf16.detach().to(device="cpu", dtype=torch.float32).contiguous()

    assert torch.isfinite(out_f32).all(), "Non-finite upscaled latent"
    out_path = BUILD_DIR / "ref_upscaler_3d_544p_to_1088p.safetensors"
    save_file(
        {"upscaled_latent": out_f32},
        str(out_path),
        metadata={
            "model": str(UPSCALER_PATH),
            "dtype": "bfloat16",
            "pytorch_cold_ms": f"{cold_ms:.3f}",
            "pytorch_warm_ms": f"{min(warm_times):.3f}",
            "pytorch_peak_alloc_mib": f"{peak_mib:.2f}",
        },
    )
    print(
        f"[Stage C Oracle] shape={tuple(out_f32.shape)} cold={cold_ms:.2f}ms "
        f"warm={min(warm_times):.2f}ms peak_alloc={peak_mib:.2f}MiB -> {out_path}",
        flush=True,
    )
    del model, out_bf16, out_f32
    free_gpu()


def run_stage_d_one(z: torch.Tensor, vae_path: Path, tag: str, out_path: Path) -> None:
    print(f"=== [Stage D Oracle] {tag}: latent={tuple(z.shape)} model={vae_path.name} ===", flush=True)
    free_gpu()
    dev = torch.device("cuda:0")
    v_sd, v_meta = comfy.utils.load_torch_file(str(vae_path), return_metadata=True)
    vae = comfy.sd.VAE(sd=v_sd, metadata=v_meta)
    vae_dt_str = str(vae.vae_dtype)

    with torch.inference_mode():
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        decoded = vae.decode(z)
        torch.cuda.synchronize(dev)
        decode_ms = (time.perf_counter() - t0) * 1000.0
        peak_mib = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)

    if decoded.ndim == 5:
        decoded = decoded.reshape(-1, decoded.shape[-3], decoded.shape[-2], decoded.shape[-1])
    decoded_cpu = decoded.detach().cpu().to(torch.float32).contiguous()
    assert torch.isfinite(decoded_cpu).all(), f"Non-finite decoded frames in {tag}"

    idx0 = [k - 1 for k in KEYFRAMES_1BASED]
    keyframes_f32 = decoded_cpu[idx0].contiguous()
    frames_u8 = torch.clamp(decoded_cpu * 255.0 + 0.5, 0.0, 255.0).to(torch.uint8).contiguous()
    kf_idx_t = torch.tensor(KEYFRAMES_1BASED, dtype=torch.int32)

    save_file(
        {
            "frames_u8": frames_u8,
            "keyframes_f32": keyframes_f32,
            "keyframe_indices_1based": kf_idx_t,
        },
        str(out_path),
        metadata={
            "tag": tag,
            "model": str(vae_path),
            "vae_dtype": vae_dt_str,
            "pytorch_decode_ms": f"{decode_ms:.3f}",
            "pytorch_peak_alloc_mib": f"{peak_mib:.2f}",
        },
    )
    print(
        f"[Stage D Oracle] {tag}: frames={tuple(frames_u8.shape)} vae_dtype={vae_dt_str} "
        f"decode={decode_ms:.2f}ms ({decode_ms/1000.0:.2f}s) peak_alloc={peak_mib:.2f}MiB -> {out_path}",
        flush=True,
    )
    del decoded, decoded_cpu, keyframes_f32, frames_u8, vae, v_sd, v_meta
    free_gpu()


def main() -> None:
    z_544p = load_video_latent(LATENT_544P)
    z_1088p = load_video_latent(LATENT_1088P)

    run_stage_c_ref(z_544p)

    run_stage_d_one(z_544p, VAE_FP16_PATH, "544p_fp16", BUILD_DIR / "ref_video_vae_544p_fp16.safetensors")
    run_stage_d_one(z_544p, VAE_INT8_PATH, "544p_int8", BUILD_DIR / "ref_video_vae_544p_int8.safetensors")
    run_stage_d_one(z_1088p, VAE_FP16_PATH, "1088p_fp16", BUILD_DIR / "ref_video_vae_1088p_fp16.safetensors")
    run_stage_d_one(z_1088p, VAE_INT8_PATH, "1088p_int8", BUILD_DIR / "ref_video_vae_1088p_int8.safetensors")

    print("=== ALL LANE 2A PYTORCH REFERENCES GENERATED CLEANLY ===", flush=True)


if __name__ == "__main__":
    main()
