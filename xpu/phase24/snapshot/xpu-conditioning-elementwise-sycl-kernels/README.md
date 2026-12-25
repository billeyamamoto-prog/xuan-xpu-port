# xpu-conditioning-elementwise-sycl-kernels — Conditioning + Elementwise SYCL Kernels

SYCL device kernel implementations for Intel Arc Pro B70 (Xe-LP+, XMX BF16/INT8
dot pipes) + oneAPI DPC++ 2026.2 / oneDNN 2026.1 / SYCL:

- **Conditioning** (extends item 40): TimeEmbedder, ConditionProj (bf16 GEMM +
  f32 fused bias + bf16 RNE), TokenRefiner (torch bf16), video/audio PatchEmbed,
  AdaLN pruned GEMV, RMSNorm+mod, QK RMSNorm+RoPE.
- **Elementwise** (extends item 44): RMSNorm, QK RMSNorm+RoPE, SwiGLU,
  residual/gated residual, bf16 GEMM (f32 acc + f32 bias + bf16 RNE).

All compute: FP32 accumulation, f32 fused bias, single bf16 RNE output cast
(matches items 40/44 rounding strategy).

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
- Independent module (`xpu-conditioning-elementwise-sycl-kernels/` only); existing
  `xpu/` paths untouched; scalar item 40/44 fallback retained

## Verification

Run host unit tests (no B70 needed):

```bash
g++ -O2 -std=c++20 -I include \
    src/kernels/conditioning_kernels.cpp \
    src/kernels/elementwise_kernels.cpp \
    src/kernels/xpu_common.cpp \
    tests/test_conditioning_elementwise_kernels.cpp \
    -o test_conditioning_elementwise_kernels
./test_conditioning_elementwise_kernels
```

On B70, build SYCL device kernels with `icpx -fsycl` (BUILD.md §2) and run
device tests vs ComfyUI/torch bf16 gold (Conditioning relL2 ≤ 3e-3,
Elementwise relL2 ≤ 1e-3 / max abs diff ≤ 2e-4).
