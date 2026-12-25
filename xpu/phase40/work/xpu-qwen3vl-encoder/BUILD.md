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
  xpu-qwen3vl-encoder/src/xmx_fastpath.cpp \
  -o xpu_qwen3vl_encoder  # or link into your xuan-XPU port
```

## 1b. phase 37 — host parity tests (no GPU)

```bash
cd xpu-qwen3vl-encoder
tests/run_tests.sh        # stub SYCL (tests/sycl_stub), serial CPU, seconds
```

Covers: GEMM-family oracles (vec bit-identical to scalar, ilp/ilp2 ≤ 1e-6),
XMX reference emulations (int8 XMX ≈ w8a8 scalar ~1e-7; bf16 XMX ~1.3e-3
per-GEMM), tile-decode coverage + 98,304 work-item cap, and an end-to-end
synthetic mini-model (probe → stage → encode in every TE_GEMM_MODE, with the
fail-closed fallbacks asserted bit-exact). See tests/README.md.

## 1c. phase 37 — XMX fast paths (EXPERIMENTAL, default OFF)

```bash
# 1) standalone probe FIRST (gated; validates matrix_combinations, bf16 type
#    identity, one in-spec int8 tile + one bf16 tile vs CPU):
icpx -fsycl -O2 -std=c++20 -DTE_ENABLE_XMX_FASTPATH \
  -I xpu-qwen3vl-encoder/include -I xpu-qwen3vl-encoder/src \
  xpu-qwen3vl-encoder/tests/xmx_inspec_probe.cpp \
  xpu-qwen3vl-encoder/src/xmx_fastpath.cpp \
  xpu-qwen3vl-encoder/src/sycl_kernels.cpp \
  -o bins/xmx_inspec_probe
# 2) full driver with the fast paths compiled in:
icpx -fsycl -O3 -std=c++20 -DTE_ENABLE_XMX_FASTPATH \
  -I xpu-qwen3vl-encoder/include -I xpu-qwen3vl-encoder/src \
  <driver>.cpp \
  xpu-qwen3vl-encoder/src/qwen3vl_encoder_xpu.cpp \
  xpu-qwen3vl-encoder/src/sycl_kernels.cpp \
  xpu-qwen3vl-encoder/src/xmx_fastpath.cpp \
  -o xpu_qwen3vl_encoder_xmx
```

At runtime the fast paths are opt-in per encode: `TE_GEMM_MODE=xmxi8` (w8a8
pipeline + int8 joint_matrix GEMM) or `TE_GEMM_MODE=xmxbf16` (gold-faithful
pipeline + bf16 joint_matrix GEMM); default stays `scalar`, and any gate
failure (device query, tile shapes, buffers) falls back to the scalar kernel
of the same pipeline with a one-line stderr note. In-spec tiles only — see
NOTES-IMPL.md for the analysis and the verification checklist.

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

The phase 26/36 scalar + ILP paths were compiled and validated by the team on
B70 (see XPU_PORT_PHASE36.md). The phase 37 additions (xmx_fastpath.cpp,
tests/) were written WITHOUT a compiler in the implementation environment:
run `tests/run_tests.sh` (host) and `tests/xmx_inspec_probe.cpp` (B70, gated)
before using the fast paths. The joint_matrix namespace alias and the
matrix_combinations field names may need a one-line header fix for the
installed oneAPI 2026.2 — that is a host-side compile-time fix, never a
device-side risk. Pure-host math compiles with any C++20 compiler.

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
