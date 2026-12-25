# Build — xpu-addguide-multiref (Intel XPU / oneAPI DPC++ 2026.2)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- Host C++: any C++20 compiler (g++/clang++) for the packing / mask / reinject
  state logic (no GPU needed).
- SYCL reinject kernel: Intel oneAPI 2026.2 (icpx/dpcpp) for the .cpp SYCL parts.

## 1. Build

Host-only (C++20, for CI / host-side parity tests):

```bash
g++ -O3 -std=c++20 -I xpu-addguide-multiref/include \
    xpu-addguide-multiref/src/xpu_addguide_layout.cpp \
    -o xpu_addguide_layout_host
```

SYCL reinject kernels (B70):

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
icpx -fsycl -O3 -std=c++20 \
  -I xpu-addguide-multiref/include \
  -fsycl xpu-addguide-multiref/src/xpu_addguide_layout.cpp \
  -o xpu_addguide_layout_xpu
```

Python bridge: expose `xpu_addguide.hpp` functions to your ComfyUI / pipeline
via pybind11 or ctypes (your existing bridge); `python/xpu_addguide_pipeline.py`
shows the calling pattern.

## 2. Compile status (honest)

Host C++ is standard C++20 and compiles without a GPU. The SYCL kernels in
`xpu_addguide_layout.cpp` have NOT been compiled (no DPC++ / B70 here); validate
on B70 with oneAPI 2026.2.

## 3. Integration into xuan-XPU port

Per denoise step:

```cpp
// host: build layout + reinject state once per prompt (C++ bridge)
auto state = xpu_addguide::build_reinject_state(...);
auto layout = xpu_addguide::build_packed_layout(...);

// per step: device-pointer-only SYCL reinject (different stream, overlaps DiT)
auto ev = xpu_addguide::launch_reinject_video_step_xpu(
    q, io_video_x, state.video_clean_latent.data(),
    state.video_denoise_mask.data(), T, H, W, sigma_v, shift_v, noise);
```

Fallback: if bridge not ready, run `build_reinject_state` + per-element replace
on host F32 (mask small, O(S)); results identical. Do not modify existing
T2VA/FL2VA/Ref2VA code.
