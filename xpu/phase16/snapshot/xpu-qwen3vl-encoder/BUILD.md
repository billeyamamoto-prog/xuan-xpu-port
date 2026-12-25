# Build — xpu-qwen3vl-encoder (Intel Arc B70 / oneAPI DPC++ 2026.2)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- Intel oneAPI 2026.2 (icpx/dpcpp, level_zero or OpenCL GPU backend)
- CMake ≥ 3.24 (optional; direct icpx also works)

## 1. Build

Host reference + TE stage/encode (C++20, no GPU):

```bash
cmake -S xpu-qwen3vl-encoder -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_qwen3vl_encoder_host
```

Or direct:

```bash
g++ -O3 -std=c++20 -I xpu-qwen3vl-encoder/include \
    xpu-qwen3vl-encoder/src/qwen3vl_encoder_xpu.cpp \
    xpu-qwen3vl-encoder/src/sycl_kernels.cpp \
    -o xpu_qwen3vl_encoder_host
```

SYCL driver + kernels (B70, oneAPI DPC++ 2026.2 / oneDNN 2026.1):

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
icpx -fsycl -O3 -std=c++20 \
  -I xpu-qwen3vl-encoder/include \
  xpu-qwen3vl-encoder/src/qwen3vl_encoder_xpu.cpp \
  xpu-qwen3vl-encoder/src/sycl_kernels.cpp \
  -o xpu_qwen3vl_encoder  # or link into your xuan-XPU port
```

## 2. XMX fast path (B70)

To delegate QKV/gate/up/down/o_proj GEMMs, RMSNorm+RoPE and SwiGLU to
`xpu-xmx-kernels` (`gemm_int8_bf16_out`, `gemm_convrot_int8_bf16_out`,
`rmsnorm_rope_inplace`, `swiglu_gated_residual`), build with
`-DXPU_USE_XMX_KERNELS=ON` and add `xpu-xmx-kernels/include` to the include path:

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
icpx -fsycl -O3 -std=c++20 \
  -DXPU_USE_XMX_KERNELS \
  -I xpu-qwen3vl-encoder/include \
  -I xpu-xmx-kernels/include \
  xpu-qwen3vl-encoder/src/qwen3vl_encoder_xpu.cpp \
  xpu-qwen3vl-encoder/src/sycl_kernels.cpp \
  xpu-xmx-kernels/src/kernels/xmx_gemm_convrot.cpp \
  xpu-xmx-kernels/src/kernels/xmx_rmsnorm_rope.cpp \
  xpu-xmx-kernels/src/kernels/xmx_swiglu.cpp \
  -o xpu_qwen3vl_encoder_xmx
```

At runtime, set `cfg.use_xmx = true` to enable the XMX fast path. Falls back to
scalar SYCL when `use_xmx == false` or any XMX call reports an error.

## 3. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the source has NOT been
compiled. Treat the sources as a prototype sketch: `reqd_sub_group_size`,
SLM layout and joint_matrix calls must be validated against the installed
oneAPI 2026.2 headers on the B70. Pure-host math compiles with any C++20
compiler.

## 3. Integration into xuan-XPU port

Per forward pass:

```cpp
xpu_qwen3vl::Qwen3VLEncoderXpu te;
te.open_and_probe("qwen3vl_te.safetensors", &err);
size_t wsb = te.plan_device_bytes(max_seq_len);
// allocate ONE device buffer (e.g. from your VMM pool), copy weights once
te.stage(q, device_buffer, wsb, &err);
te.encode(token_ids, S, mrope_pos_3xs, out, &err);   // out.hidden_bf16 [S, hidden]
te.release();
```

Fallback: keep the existing ComfyUI/torch TE path; this module is independent
and does not modify it. Do not load weights twice / overcommit VRAM.
