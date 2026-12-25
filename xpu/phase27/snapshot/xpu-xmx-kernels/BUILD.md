# Build — xpu-xmx-kernels (Intel Arc Pro B70 / oneAPI DPC++ 2026.2 / oneDNN 2026.1)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- C++20 compiler (g++/clang++/icpx) for host reference + test (no GPU needed).
- Intel oneAPI 2026.2 (icpx/dpcpp) + oneDNN 2026.1 for SYCL device kernels
  (B70 only).

## 1. Build host reference + test (C++20, compiles anywhere)

```bash
cmake -S xpu-xmx-kernels -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_xmx_kernels_host xpu_xmx_kernels_test
```

Or direct:

```bash
g++ -O2 -std=c++20 -I xpu-xmx-kernels/include \
    xpu-xmx-kernels/src/kernels/xmx_gemm_convrot.cpp \
    xpu-xmx-kernels/src/kernels/xmx_rmsnorm_rope.cpp \
    xpu-xmx-kernels/src/kernels/xmx_swiglu.cpp \
    xpu-xmx-kernels/src/onednn/xmx_conv3d.cpp \
    xpu-xmx-kernels/src/onednn/xmx_conv1d.cpp \
    xpu-xmx-kernels/src/onednn/xmx_snake_attn.cpp \
    xpu-xmx-kernels/tests/test_xmx_kernels.cpp \
    -o xpu_xmx_kernels_test
./xpu_xmx_kernels_test
```

## 2. Build SYCL device kernels (B70, oneAPI DPC++ 2026.2 / oneDNN 2026.1)

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-xmx-kernels -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_BUILD_SYCL=ON
ninja -C build -j$(nproc) xpu_xmx_kernels_sycl
```

On B70, replace the host reference stubs in `src/*` with real SYCL device
kernels:
- `src/kernels/xmx_gemm_convrot.cpp` → XMX `joint_matrix` INT8 ConvRot GEMM
- `src/kernels/xmx_rmsnorm_rope.cpp` → XMX RMSNorm + split-half RoPE
- `src/kernels/xmx_swiglu.cpp` → XMX SwiGLU + gated residual
- `src/onednn/xmx_conv3d.cpp` → oneDNN conv3d primitive (BF16, FP32 acc)
- `src/onednn/xmx_conv1d.cpp` → oneDNN conv1d / conv_transpose1d
- `src/onednn/xmx_snake_attn.cpp` → snake activation + XMX attention

oneDNN 2026.1 matmul/convolution primitives support BF16 with FP32
accumulation, matching item 40/44 rounding strategy.

## 3. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the SYCL device portions
are NOT compiled. Host C++20 reference implementations compile standalone; run
`./xpu_xmx_kernels_test` to validate bf16 RNE, conv3d, conv1d, snake on the
host before porting kernels to B70.

## 4. Integration into xuan-XPU pipeline (items 23/17/27/26)

Per layer / block:

```cpp
xpu_xmx::XmxKernels kerns(cfg);
// TE QKV / gate/up / down / o_proj (INT8 ConvRot weights)
kerns.gemm_convrot_int8_bf16_out(act, M, K, w, w_scale, bias, out, N, q, &err);
// TE INT8 act x INT8 weight GEMM (gate/up projections with int8 act)
kerns.gemm_int8_bf16_out(act_i8, M, K, a_scale, w_i8, w_scale, bias, out, N, q, &err);
// TE RMSNorm + RoPE (in-place on packed qkv)
kerns.rmsnorm_rope_inplace(qkv, S, H, D, rot_dim, norm_w, cos, sin, eps, q, &err);
// TE SwiGLU + gated residual
kerns.swiglu_gated_residual(gate, up, x, gate_res, value, out, n, q, &err);
// Video VAE conv3d
kerns.conv3d_bf16(input, N, C, T, H, W, weight, Cout, Kt, Kh, Kw,
                  bias, output, oT, oH, oW, q, &err);
// Audio VAE conv1d / conv_transpose1d / snake
kerns.conv1d_bf16(...);
kerns.conv_transpose1d_bf16(...);
kerns.snake_bf16(input, output, n, alpha, q, &err);
// Attention
kerns.attention_bf16(Q, K, V, out, Sq, Sk, H, D, causal, q, &err);
```

Fallback: keep existing scalar kernels; this module is independent and selected
via `use_xmx_kernels` flag. Do not modify existing xpu/ paths.
