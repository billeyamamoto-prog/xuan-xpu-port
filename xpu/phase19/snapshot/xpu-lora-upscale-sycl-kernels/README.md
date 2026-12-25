# xpu-lora-upscale-sycl-kernels — LoRA Fold + Stage C SYCL Device Kernels

SYCL device kernel implementations for Intel Arc Pro B70 (Xe-LP+, XMX BF16/INT8
dot pipes) + oneAPI DPC++ 2026.2 / oneDNN 2026.1 / SYCL:

- **LoRA / Turbo 4-step fold**: dequant INT8 ConvRot W → FP32 → inverse-Hadamard
  (unrotate) → add (alpha/rank)·(B@A) LoRA delta → Hadamard ConvRot (re-rotate)
  → quant → pack btiled INT8, all in-place on GPU.
- **Stage C 3D latent upscaler**: denorm → patch embed → per-block
  (GroupNorm(32)+SiLU + 3D conv L3-tiled GEMM + emb_proj + residual) +
  temporal conv → post norm → conv_out → pixel_shuffle_2x → renorm → output.
  Slab-based (slab_frames=16, halo) temporal processing with slab-edge dedup.

## Build status

**NOT compiled here** — this environment has no DPC++ compiler / Arc B70.
Host C++20 reference implementations compile standalone with `g++ -std=c++20`.
SYCL device kernels are stubs structured for fill-in on B70.

See BUILD.md for host + SYCL build instructions.

## Safety rules

- Kernels see device pointers only
- Weights copied once via pinned staging
- Single kernel launch ≤ 98,304 work-items
- No weight overcommit
- Independent module (`xpu-lora-upscale-sycl-kernels/` only); existing `xpu/`
  paths untouched; item 37 scalar fallback retained

## Verification

Run host unit tests (no B70 needed):

```bash
g++ -O2 -std=c++20 -I include \
    src/kernels/lora_fold_kernels.cpp \
    src/kernels/xpu_common.cpp \
    src/kernels/upscaler_3d_kernels.cpp \
    tests/test_lora_upscale_kernels.cpp \
    -o test_lora_upscale_kernels
./test_lora_upscale_kernels
```

On B70, build SYCL device kernels with `icpx -fsycl` (BUILD.md §2) and run
device tests vs ComfyUI/torch bf16 gold (relL2 ≤ 3e-3).
