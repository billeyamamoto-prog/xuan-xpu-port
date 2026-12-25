# Build — xpu-fusion (Intel Arc B70 / oneAPI DPC++ 2026.2)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- Intel oneAPI 2026.2 (icpx/dpcpp, level_zero or OpenCL GPU backend)
- C++20 compiler for the host scheduling logic (no GPU needed)

## 1. Build

Host scheduling logic (C++20, no GPU):

```bash
g++ -O3 -std=c++20 -I xpu-fusion/include \
    xpu-fusion/src/xpu_fusion_xpu.cpp \
    -o xpu_fusion_host
```

SYCL kernels + driver (B70):

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
icpx -fsycl -O3 -std=c++20 \
  -I xpu-fusion/include \
  xpu-fusion/src/sycl_fusion_kernels.cpp \
  xpu-fusion/src/xpu_fusion_xpu.cpp \
  -o xpu_fusion  # or link into your xuan-XPU port
```

No oneDNN required for the prototype. To switch GEMM/MLP/down_proj inner loops to
XMX joint_matrix via the xpu-xmx-kernels tarball (sibling directory), build with
`-DXPU_USE_XMX_KERNELS` and add `xpu-xmx-kernels/include` to the include path:

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
icpx -fsycl -O3 -std=c++20 \
  -DXPU_USE_XMX_KERNELS \
  -I xpu-fusion/include \
  -I xpu-xmx-kernels/include \
  xpu-fusion/src/sycl_fusion_kernels.cpp \
  xpu-fusion/src/xpu_fusion_xpu.cpp \
  xpu-xmx-kernels/src/kernels/xmx_gemm_convrot.cpp \
  xpu-xmx-kernels/src/kernels/xmx_rmsnorm_rope.cpp \
  xpu-xmx-kernels/src/kernels/xmx_swiglu.cpp \
  xpu-xmx-kernels/src/onednn/xmx_conv3d.cpp \
  xpu-xmx-kernels/src/onednn/xmx_conv1d.cpp \
  xpu-xmx-kernels/src/onednn/xmx_snake_attn.cpp \
  -o xpu_fusion_xmx
```

At runtime, set `cfg.use_xmx = true` (in `FusionConfig` or `MlpFusionConfig`) to
delegate gate/up GEMM (`launch_fused_gemm_residual_xpu` → XMX `gemm_int8_bf16_out`),
down_proj GEMM (`launch_fused_downproj_quant_xpu`) and RMSNorm
(`launch_fused_rmsnorm_convrot_quant_xpu`) to XMX joint_matrix. Falls back to
scalar SYCL when `use_xmx == false` or the XMX call reports an error.

Note: `launch_fused_gemm_residual_xpu` takes int8 act input, which matches XMX's
`gemm_int8_bf16_out` (int8 act × int8 weight, per-row/col f32 scale, f32 acc,
bf16 RNE out, fused bf16 bias optional). Only down_proj GEMM (bf16 SwiGLU act)
uses `gemm_convrot_int8_bf16_out`; RMSNorm uses `rmsnorm_rope_inplace`.

To hand-write XMX joint_matrix instead of using xpu-xmx-kernels, replace the
scalar dot products in `sycl_fusion_kernels.cpp` with
`ext::oneapi::experimental::matrix` (bf16 16x16x16 / 32x64x32), keeping the
fusion structure.

## 2. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the source has NOT been
compiled. The host scheduling logic is standard C++20 and compiles standalone;
the SYCL portions are compile-checked skeletons whose `stage()` sub-allocation
+ per-tensor `q.memcpy` must be filled in on the B70.

## 3. Integration into xuan-XPU port

Per MLP layer:

```cpp
xpu_fusion::FusionConfig cfg;   // block=256, use_esimd=false initially
size_t wsb = xpu_fusion::fused_mlp_workspace_bytes(M, hidden, ffn);
// allocate ONE device buffer from your VmmPool
xpu_fusion::PinnedStaging staging(q, 4ull*1024*1024);
// weights staged once via staging.upload_to(...)
auto ev1 = xpu_fusion::launch_fused_gemm_residual_xpu(
    q, act_q_i8, act_scale, w_gate, w_gate_scale, nullptr, gate_tmp,
    M, ffn, hidden, cfg.a_tiled);
auto ev2 = xpu_fusion::launch_fused_downproj_quant_xpu(
    q, gate_tmp, w_down, w_down_scale, x_residual, out,
    M, hidden, ffn, cfg.convrot_group, cfg.rms_norm_eps, depends_on={ev1});
```

Fallback: keep existing dense/p10 op launchers; this module is independent and
is selected via a `use_fusion` flag.
