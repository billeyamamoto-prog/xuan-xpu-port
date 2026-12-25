# xpu-xmx-kernels — XMX/oneDNN Fast Kernels for TE / VAE / Attention

Performance-optimized kernels for Intel Arc Pro B70 (Xe-LP+, XMX BF16/INT8 dot
pipes) using oneAPI 2026.2 / oneDNN 2026.1 / SYCL.

## What this provides

- TE INT8 ConvRot GEMM (QKV, gate/up, down, o_proj) with XMX joint_matrix
  blocking/tiling/SLM/double-buffering
- Fused RMSNorm + split-half RoPE
- SwiGLU + gated residual epilogue
- oneDNN-backed conv3d / conv1d / conv_transpose1d (video/audio VAE)
- Snake activation (audio VAE)
- XMX attention (SLM-staged K/V)

All compute in BF16 dot + FP32 accumulation, single BF16 RNE output cast
(matches item 40/44 rounding strategy).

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
- Independent module (`xpu-xmx-kernels/` only); existing `xpu/` paths untouched

## Verification

Run host unit tests (no B70 needed):

```bash
g++ -O2 -std=c++20 -I include \
    src/kernels/xmx_gemm_convrot.cpp \
    src/kernels/xmx_rmsnorm_rope.cpp \
    src/kernels/xmx_swiglu.cpp \
    src/onednn/xmx_conv3d.cpp \
    src/onednn/xmx_conv1d.cpp \
    src/onednn/xmx_snake_attn.cpp \
    tests/test_xmx_kernels.cpp \
    -o test_xmx_kernels
./test_xmx_kernels
```

On B70, build SYCL device kernels with `icpx -fsycl` (BUILD.md §2) and run
device tests vs ComfyUI/torch bf16 gold (relL2 ≤ 3e-3).
