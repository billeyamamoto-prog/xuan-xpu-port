# Build — xpu-bf16-attn (Intel Arc B70 / oneAPI DPC++ 2026.2)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- Intel oneAPI 2026.2 (icpx/dpcpp, level_zero or OpenCL GPU backend)

## 1. Build

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
icpx -fsycl -O3 -std=c++20 \
  -I xpu-bf16-attn/include \
  xpu-bf16-attn/src/xpu_bf16_attn.cpp \
  -o libxpu_bf16_attn  # or link into your xuan-XPU port
```

No oneDNN required for the prototype. To switch to XMX joint_matrix via the
xpu-xmx-kernels tarball (sibling directory), build with `-DXPU_USE_XMX_KERNELS`
and add `xpu-xmx-kernels/include` to the include path:

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
icpx -fsycl -O3 -std=c++20 \
  -DXPU_USE_XMX_KERNELS \
  -I xpu-bf16-attn/include \
  -I xpu-xmx-kernels/include \
  xpu-bf16-attn/src/xpu_bf16_attn.cpp \
  xpu-xmx-kernels/src/kernels/xmx_gemm_convrot.cpp \
  xpu-xmx-kernels/src/kernels/xmx_rmsnorm_rope.cpp \
  xpu-xmx-kernels/src/kernels/xmx_swiglu.cpp \
  xpu-xmx-kernels/src/onednn/xmx_conv3d.cpp \
  xpu-xmx-kernels/src/onednn/xmx_conv1d.cpp \
  xpu-xmx-kernels/src/onednn/xmx_snake_attn.cpp \
  -o libxpu_bf16_attn_xmx
```

At runtime, set `cfg.use_xmx = true` to delegate `launch_attn_bf16_flash_xpu`
to `XmxKernels::attention_bf16` (joint_matrix, SLM-staged K/V). Falls back to
the scalar SYCL kernel when `use_xmx == false`, `output_f16 == true`, or the XMX
call reports an error.

To hand-write XMX joint_matrix instead of using xpu-xmx-kernels, replace the
QK/PV inner loops in `bf16_flash_kernel` with `ext::oneapi::experimental::matrix`
(bf16 16x16x16 / 32x64x32), keeping the online-softmax structure.

## 2. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the source has NOT been
compiled. The kernel is a correctness-first sketch (see NOTE in source); the
per-row online-softmax inner loop must be rewritten serially per q-row (or with
sub-group m/l/acc scan) on B70 before use.

## 3. Integration into xuan-XPU port

Per attention call:

```cpp
xpu_bf16_attn::Bf16AttnConfig cfg;   // block_q=64, block_kv=64, causal=true
size_t wsb = xpu_bf16_attn::bf16_flash_workspace_bytes(S, H, D);
// allocate ONE device buffer from your VMM pool
auto ev = xpu_bf16_attn::launch_attn_bf16_flash_xpu(
    q, q_bf16, q_stride, k_bf16, k_stride, v_bf16, v_stride,
    out, out_stride, S, H, D, attn_scale, cfg);
```

Fallback: keep your existing dense omni sidecar path; this module is independent
and does not modify it. Dispatch on precision==bf16 && S within limits.
