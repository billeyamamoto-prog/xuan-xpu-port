# Build — xpu-conditioning-elementwise-sycl-kernels (Intel Arc Pro B70 / oneAPI DPC++ 2026.2 / oneDNN 2026.1)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- C++20 compiler (g++/clang++/icpx) for host reference + test (no GPU needed).
- Intel oneAPI 2026.2 (icpx/dpcpp) + oneDNN 2026.1 for SYCL device kernels
  (B70 only).

## 1. Build host reference + test (C++20, compiles anywhere)

```bash
cmake -S xpu-conditioning-elementwise-sycl-kernels -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_conditioning_elementwise_sycl_kernels_host \
         xpu_conditioning_elementwise_sycl_kernels_test
./build/xpu_conditioning_elementwise_sycl_kernels_test
```

Or direct:

```bash
g++ -O2 -std=c++20 -I xpu-conditioning-elementwise-sycl-kernels/include \
    xpu-conditioning-elementwise-sycl-kernels/src/kernels/conditioning_kernels.cpp \
    xpu-conditioning-elementwise-sycl-kernels/src/kernels/elementwise_kernels.cpp \
    xpu-conditioning-elementwise-sycl-kernels/src/kernels/xpu_common.cpp \
    xpu-conditioning-elementwise-sycl-kernels/tests/test_conditioning_elementwise_kernels.cpp \
    -o xpu_conditioning_elementwise_sycl_kernels_test
./xpu_conditioning_elementwise_sycl_kernels_test
```

## 2. Build SYCL device kernels (B70, oneAPI DPC++ 2026.2 / oneDNN 2026.1)

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-conditioning-elementwise-sycl-kernels -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_BUILD_SYCL=ON
ninja -C build -j$(nproc) xpu_conditioning_elementwise_sycl_kernels_sycl
```

On B70, replace the host reference stubs in `src/kernels/*` with real SYCL
device kernels:
- `conditioning_kernels.cpp` → ConditionProj / token_refiner / patch embed /
  AdaLN GEMV / RMSNorm+mod / QK RoPE / TimeEmbedder (XMX joint_matrix /
  oneDNN BF16 GEMM with FP32 accumulation)
- `elementwise_kernels.cpp` → RMSNorm / QK RoPE / SwiGLU / residual / gated
  residual / bf16 GEMM (XMX joint_matrix or oneDNN)
- `xpu_common.cpp` → shared bf16 RNE / FP32 GEMM / RMSNorm / SwiGLU / RoPE

oneDNN 2026.1 matmul primitives support BF16 with FP32 accumulation, matching
item 40/44 rounding strategy.

## 3. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the SYCL device portions
are NOT compiled. Host C++20 reference implementations compile standalone; run
`./xpu_conditioning_elementwise_sycl_kernels_test` to validate bf16 RNE,
RMSNorm, QK RoPE, SwiGLU, residual, GEMM, ConditionProj on the host before
porting kernels to B70.

## 4. Integration with items 40/44

These SYCL kernels replace the stub bodies in item 40's
`src/conditioning_xpu.cpp` and item 44's `src/elementwise_xpu.cpp`. The host
wrapper classes (`ConditioningModuleXpu`, `ElementwiseXpu`) from items 40/44
delegate to these kernels.

Integration flow (per denoise step, conditioning runs once per sample before
DiT blocks):
```
1. TimeEmbedder(t) → t_emb_bf16
2. ConditionProj(text_in) → cond_bf16  (f32 fused bias → bf16 RNE)
3. TokenRefiner(cond_bf16) → text_out_bf16  (torch bf16)
4. Video/Audio PatchEmbed → patch tokens_bf16  (bf16 linear)
5. RoPE cos/sin from position_ids (f32)
6. AdaLN precompute → 6× mod tables per layer
7. Per DiT block: RMSNorm+mod → qkv_rope → attn → MLP
```
Do not modify existing `xpu/` paths; item 40/44 host drivers remain the entry
point, delegating to these kernels.
