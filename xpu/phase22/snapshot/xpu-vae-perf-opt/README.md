# xpu-vae-perf-opt — VAE performance optimization for Intel XPU

Standalone VAE performance optimization module for the xuan-XPU port of
MiniMax-H3 on Intel Arc Pro B70 (oneAPI 2026.2 / oneDNN 2026.1 / SYCL).

## What it does

Provides bf16/f16 mixed-precision fast paths and oneDNN/XMX joint_matrix
acceleration for VAE encode/decode ops:

| Op | Fast path | Fallback |
|------|-----------|----------|
| conv3d (video VAE enc/dec) | oneDNN convolution_direct (bf16/f16) | scalar SYCL |
| conv1d (audio VAE) | oneDNN convolution_direct (bf16/f16) | scalar SYCL |
| conv_transpose1d (audio VAE) | oneDNN matmul per kernel tap (bf16) | scalar SYCL |
| linear (x_embedder / proj_out) | oneDNN matmul, explicit strides (bf16/f16) | scalar SYCL |
| attention (video decoder ViT3D) | oneDNN batched matmul + online-softmax kernel (bf16) | scalar SYCL |
| SwiGLU FFN | oneDNN matmul ×3 + fused silu-mul epilogue (bf16) | scalar SYCL |
| RVQ quantizer (audio encode) | own SYCL kernel, batched bf16 distance | scalar SYCL |
| AttNProjection (audio encode) | routes through the linear matmul path | scalar SYCL |

Precision modes: FP32 (baseline passthrough), BF16 (f32 accumulation, bf16 RNE
output), F16 (oneDNN + isfinite output check). Why oneDNN matmul instead of a
hand-rolled joint_matrix flash kernel for attention: see `NOTES-IMPL.md` §2.

## CLI flags / config (VaePerfOptConfig)

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| precision | VaePrecision | BF16 | FP32 / BF16 / F16 |
| use_xmx_conv3d | bool | true | delegate conv3d to XMX |
| use_xmx_conv1d | bool | true | delegate conv1d/transpose to XMX |
| use_xmx_linear | bool | true | delegate linear to XMX |
| use_xmx_attention | bool | true | delegate attention to XMX |
| use_xmx_swiglu | bool | true | delegate SwiGLU to XMX |
| batched_kernels | bool | true | fused batched launches |
| max_batch_items | int32 | 98304 | work-item cap per launch |

## Build

```bash
# Host reference (any C++20 host, no GPU)
cmake -S xpu-vae-perf-opt -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target xpu_vae_perf_opt_host
cmake --build build -j$(nproc) --target xpu_vae_perf_opt_test
./build/xpu_vae_perf_opt_test

# SYCL device build with all fast paths (B70 only, oneAPI 2026.2 + oneDNN 2026.1)
cmake -S xpu-vae-perf-opt -B build_sycl -DCMAKE_BUILD_TYPE=Release \
  -DXPU_BUILD_SYCL=ON -DXPU_USE_ONEDNN=ON -DXPU_USE_XMX_KERNELS=ON
cmake --build build_sycl -j$(nproc)
```

Fast-path calls need a device workspace sized by the `*_workspace_bytes()`
helpers (64-byte aligned USM, caller-owned) and an in-order queue; see
`BUILD.md` §3 and `NOTES-IMPL.md`.

See `BUILD.md` for details, `DESIGN.md` for full design, `BENCHMARK.md` for
benchmark plan, `NOTES-IMPL.md` for implementation notes and the B70 runbook.

## Integration

`xpu-vae-perf-opt/` is a new standalone module; existing `xpu/*` paths are
untouched (additive only). Integrate by calling `VaePerfOptXpu` methods at the
VAE `stage()`/`decode()`/`encode()` boundaries; on failure (XMX unavailable)
fall back to existing scalar SYCL kernels.

## Safety rules (unchanged)

- Kernels see device pointers only (USM validated before launch); pinned
  staging for H2D stays the caller's job
- Single custom kernel launch ≤ 98,304 work-items (chunked via `for_each_1d`)
- No weight overcommit; no hidden allocations; workspace bounds checked
  strictly (oneDNN `scratchpad_mode::user`)
- One oneDNN engine per process; in-order queue required
- Existing xpu/ paths untouched
- No private paths/keys/personal data; Apache-2.0; no ComfyUI code copied

## Status

Fast paths implemented (oneDNN 2026.1 + module SYCL kernels) but **not
compiled here** — this environment has no DPC++/B70. The host C++20 reference
and tests build with g++ wherever SYCL headers are available (any oneAPI
install; no GPU needed) and fast paths return `false` on host builds (scalar
fallback). All device-side behavior is marked "needs B70 + DPC++ verification"
in `NOTES-IMPL.md` (verify-points, build commands, runbook).

## Attribution

Original code, Apache-2.0, derivative of xuan's VAE designs
(https://github.com/yixuzang01-design/xuan) and public Intel oneAPI/oneDNN/XMX
programming guidance. Public information only; no ComfyUI code copied; no
private files/keys/personal data.
