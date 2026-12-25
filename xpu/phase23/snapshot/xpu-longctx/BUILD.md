# Build — xpu-longctx (Intel Arc B70 / oneAPI DPC++ 2026.2)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- Intel oneAPI 2026.2 (icpx/dpcpp, level_zero or OpenCL GPU backend)
- C++20 compiler for the host scheduling logic (no GPU needed)

## 1. Build

Host scheduling logic (C++20, no GPU):

```bash
g++ -O3 -std=c++20 -I xpu-longctx/include \
    xpu-longctx/src/xpu_longctx_xpu.cpp \
    -o xpu_longctx_host
```

SYCL kernels + driver (B70):

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
icpx -fsycl -O3 -std=c++20 \
  -I xpu-longctx/include \
  xpu-longctx/src/sycl_kernels.cpp \
  xpu-longctx/src/xpu_longctx_xpu.cpp \
  -o xpu_longctx  # or link into your xuan-XPU port
```

No oneDNN required for the prototype. To switch to XMX joint_matrix via the
xpu-xmx-kernels tarball (sibling directory), build with `-DXPU_USE_XMX_KERNELS`
and add `xpu-xmx-kernels/include` to the include path:

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
icpx -fsycl -O3 -std=c++20 \
  -DXPU_USE_XMX_KERNELS \
  -I xpu-longctx/include \
  -I xpu-xmx-kernels/include \
  xpu-longctx/src/sycl_kernels.cpp \
  xpu-longctx/src/xpu_longctx_xpu.cpp \
  xpu-xmx-kernels/src/kernels/xmx_gemm_convrot.cpp \
  xpu-xmx-kernels/src/kernels/xmx_rmsnorm_rope.cpp \
  xpu-xmx-kernels/src/kernels/xmx_swiglu.cpp \
  xpu-xmx-kernels/src/onednn/xmx_conv3d.cpp \
  xpu-xmx-kernels/src/onednn/xmx_conv1d.cpp \
  xpu-xmx-kernels/src/onednn/xmx_snake_attn.cpp \
  -o xpu_longctx_xmx
```

At runtime, set `cfg.use_xmx = true` to delegate dense attention to
`XmxKernels::attention_bf16` (joint_matrix, SLM-staged K/V). Falls back to the
scalar Q-chunked SYCL kernel when `use_xmx == false`, `output_bf16 == false`,
`sliding_window == true`, or the XMX call reports an error.

To hand-write XMX joint_matrix instead of using xpu-xmx-kernels, replace the
serial QK dot in `qchunked_flash_attn_kernel` with
`ext::oneapi::experimental::matrix` (bf16 16x16x16 / 32x64x32), keeping the
online-softmax and Spark top-k block-pruning structure.

## 2. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the source has NOT been
compiled. The host scheduling logic (`make_longctx_step_plan`,
`make_twopass_plan`) is standard C++20 and compiles standalone; the SYCL kernel
is a correctness-first prototype whose `qchunked_flash_attn_kernel` inner loop
must be validated on B70 (see kernel NOTE comments).

## 3. Integration into xuan-XPU port

Per attention call:

```cpp
xpu_longctx::LongCtxConfig cfg;   // block_q=256, block_kv=64, topk_ratio=0.20
size_t wsb = xpu_longctx::longctx_workspace_bytes(S, H, D, cfg, s_prefix);
// allocate ONE device buffer from your VmmPool; set prefix KV once per step
xpu_longctx::LongCtxAttention attn;
attn.set_prefix_kv(prefix_k, prefix_v, s_prefix);
auto ev = attn.attend(q, q_bf16, q_stride, k_bf16, k_stride,
                      v_bf16, v_stride, out, out_stride,
                      S, H, D, attn_scale, cfg);
```

Two-pass step scheduling (mirror xuan Stage A→B1→C→B2→D):

```cpp
auto steps1 = xpu_longctx::make_longctx_step_plan(steps1, dense_steps1, 0.20f);
auto twopass = xpu_longctx::make_twopass_plan(steps1, 4);
```

Fallback: keep your existing dense omni sidecar path; this module is independent
and does not modify it. Dispatch on `use_longctx` flag.
