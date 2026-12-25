# Build — xpu-vae-perf-opt (Intel Arc B70 / oneAPI DPC++ 2026.2 / oneDNN 2026.1)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- Intel oneAPI 2026.2 (icpx/dpcpp, level_zero or OpenCL GPU backend)
- oneDNN 2026.1 (dnnl) — required only for the oneDNN fast paths
  (`-DXPU_USE_ONEDNN=ON`); the module SYCL helper kernels do not need it
- CMake ≥ 3.24 (optional; direct icpx also works)

## 1. Build

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2

# Host reference build (any C++20 host, no GPU needed — compiles standalone)
cmake -S xpu-vae-perf-opt -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target xpu_vae_perf_opt_host
cmake --build build -j$(nproc) --target xpu_vae_perf_opt_test

# Run host unit tests
./build/xpu_vae_perf_opt_test

# SYCL device build with all fast paths (B70 only)
cmake -S xpu-vae-perf-opt -B build_sycl -DCMAKE_BUILD_TYPE=Release \
  -DXPU_BUILD_SYCL=ON -DXPU_USE_ONEDNN=ON -DXPU_USE_XMX_KERNELS=ON
cmake --build build_sycl -j$(nproc)
```

Compile-time gates (`include/vae_perf_opt.hpp` + `src/vae_perf_opt.cpp`):
- `XPU_USE_ONEDNN` — oneDNN 2026.1 conv/deconv/matmul primitives (conv3d,
  conv1d, conv_transpose1d, linear, attention, SwiGLU GEMMs).
- `XPU_USE_XMX_KERNELS` — module SYCL helper kernels (attention online-softmax
  + normalize epilogues, SwiGLU silu-mul epilogue, RVQ distance kernel, f16
  isfinite check, f32↔bf16 conversions).
- Neither defined → every fast-path method validates args and returns `false`
  (scalar fallback preserved). attention/SwiGLU/convT1d need BOTH gates.

Direct icpx (no CMake, B70):
```bash
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -fsycl-unnamed-lambda -O3 -std=c++20 \
  -DXPU_USE_ONEDNN -DXPU_USE_XMX_KERNELS \
  -I xpu-vae-perf-opt/include \
  xpu-vae-perf-opt/src/vae_perf_opt.cpp -c -o vae_perf_opt.o
# link with -ldnnl for the oneDNN paths
```

Direct g++ (host, no CMake):
```bash
g++ -std=c++20 -Wall -Wextra -O2 \
  -I xpu-vae-perf-opt/include \
  xpu-vae-perf-opt/src/vae_perf_opt.cpp \
  xpu-vae-perf-opt/tests/test_vae_perf_opt.cpp \
  -o test_vae_perf_opt
```

## 2. Compile status (honest)

This environment has no DPC++ compiler / Arc B70 / oneDNN headers, so the
oneDNN and SYCL fast-path sections have NOT been compiled. The host C++20
reference (`src/vae_perf_opt.cpp` without the gates, `tests/test_vae_perf_opt.cpp`)
is standard C++20 and compiles anywhere with `g++ -std=c++20`; on such a build
every fast-path method returns `false` so callers fall back to the existing
scalar SYCL kernels. The oneDNN 2026.1 / SYCL 2026.2 API spellings were written
against the public docs and are listed as verify-points in `NOTES-IMPL.md`
§6 — check them on the first B70 compile.

## 3. Integration into xuan-XPU port

`xpu-vae-perf-opt/` is a new standalone module; existing `xpu/*` paths are
untouched. Integrate by having the VAE modules call `VaePerfOptXpu` methods:

```cpp
#include "vae_perf_opt.hpp"

// Configure (once)
xpu_vae_perf_opt::VaePerfOptConfig cfg;
cfg.precision = xpu_vae_perf_opt::VaePrecision::BF16;
cfg.use_xmx_conv3d = cfg.use_xmx_conv1d = cfg.use_xmx_attention =
    cfg.use_xmx_swiglu = cfg.use_xmx_linear = true;
xpu_vae_perf_opt::VaePerfOptXpu opt;
opt.configure(cfg, &err);

// Allocate one device workspace per op size from the *_workspace_bytes()
// helpers (64-byte aligned USM). conv3d (video VAE): try the fast path,
// fall back to the scalar kernel on any failure.
size_t ws_need = xpu_vae_perf_opt::VaePerfOptXpu::conv3d_workspace_bytes(
    N, C, T, H, W, Cout, Kt, Kh, Kw);
void* ws = alloc_device_64b(ws_need);   // caller-owned, no overcommit
if (!opt.conv3d_bf16(q, input, N, C, T, H, W, weight, Cout, Kt, Kh, Kw,
                     bias, output, oT, oH, oW, &err, ws, ws_need)) {
    // scalar fallback: existing xpu-video-vae-encode conv3d kernel
    launch_causal_conv3d(q, ...);
}
```

Notes:
- Fast-path methods take optional trailing `(std::string* err, void* workspace,
  size_t workspace_bytes)` parameters; old call sites keep compiling.
- All fast-path calls require an **in-order** SYCL queue and device (USM)
  pointers; host pointers are rejected before launch.
- Wire into `xpu-av-vd` (audio/video VAE decode), `xpu-video-vae-encode`
  (video VAE encoder), and `xpu-audio-vae-encode` (audio VAE encoder) at their
  `stage()`/`decode()`/`encode()` boundaries. No public interface changes to
  existing modules; this module is additive.
