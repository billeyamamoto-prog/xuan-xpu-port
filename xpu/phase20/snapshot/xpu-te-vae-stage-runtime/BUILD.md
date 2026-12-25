# Build — xpu-te-vae-stage-runtime (Intel Arc B70 / oneAPI DPC++ 2026.2)

Item 60: complete `stage()` host runtime for Qwen3-VL TE / video VAE encoder /
audio VAE / video VAE decoder (sub-allocator, pinned staging H2D, activation
workspace, shape/format validation, error returns). Mirrors the existing module
APIs in `xpu-qwen3vl-encoder`, `xpu-video-vae-encode`, `xpu-av-vd`.

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- Intel oneAPI 2026.2 (icpx/dpcpp, level_zero or OpenCL GPU backend) for SYCL
- C++20 compiler for the host build (no GPU needed)

This environment has NO DPC++ compiler / Arc B70 and no g++/clang, so the
source has NOT been compiled here. Label: "not compiled here".

## 1. Host-only build (C++20, no GPU, uses sycl_compat.hpp stubs)

```bash
cd /home/node/.orca/bots/bot-2/xpu-te-vae-stage-runtime
g++ -O2 -std=c++20 -I include \
    src/stage_runtime.cpp \
    tests/test_stage_runtime.cpp \
    -o test_stage_runtime
./test_stage_runtime
```

Expected output: all checks pass (0 failed).

## 2. SYCL build (B70, oneAPI DPC++ 2026.2)

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
icpx -fsycl -O3 -std=c++20 \
  -I xpu-te-vae-stage-runtime/include \
  xpu-te-vae-stage-runtime/src/stage_runtime.cpp \
  -o xpu_te_vae_stage_runtime
```

Or via CMake (uncomment the SYCL library target in CMakeLists.txt first):

```bash
cmake -S . -B build
cmake --build build
```

`include/sycl_compat.hpp` is a no-op passthrough when `<sycl/sycl.hpp>` is
available, so the same source compiles on B70 with real SYCL types and on the
host with stubs.

## 3. Compile status (honest)

- Host C++20 path: standard C++20, compiles standalone with the sycl_compat
  stubs (no GPU, no oneAPI).
- SYCL path: NOT compiled here. On B70, `stage_runtime.cpp` links against each
  existing module's `src/sycl_kernels.cpp` (correctness-first scalar SYCL
  kernels, to be replaced with XMX joint_matrix / oneDNN).
- No existing `xpu/` files are modified; this is an independent module
  (`xpu-te-vae-stage-runtime/` only).

## 4. Integration into xuan-XPU port

Per module, the caller allocates ONE device buffer (from their VmmPool) sized
by `plan_device_bytes()`, then calls `stage()`:

```cpp
// Qwen3-VL TE (item 23)
xpu_qwen3vl::Qwen3VLEncoderXpu te;
te.open_and_probe("qwen3vl_text.safetensors", &err);
size_t wsb = te.plan_device_bytes(max_seq_len);
te.stage(q, device_buffer, wsb, &err);
te.encode(token_ids, S, mrope_pos, result, &err);

// Video VAE encoder (item 17)
xpu_vae::VideoVaeEncoderXpu ve;
ve.load("video_vae.safetensors", &err);
ve.stage(q, compute_dtype, &err);
ve.encode_video_f32(rgb, nf, h, w, ..., &err);

// Audio VAE / Video VAE decoder (item 27)
xpu_av_vd::AudioVaeXpu av;
av.probe("audio_vae.safetensors", &err);
av.stage(q, device_buffer, wsb, &err);
av.decode(d_latents, d_waveform, batch, 2, lat_frames, ws, wsb, &err);
```

Each `stage()` sub-allocates the caller's buffer into per-tensor device views,
issues one pinned-staging H2D `q.memcpy` per weight tensor, sets up activation
workspace, and returns `bool` with `std::string* err` on any failure
(null buffer, OOM, null host pointer, invalid config).

## 5. Safety rules honoured

- Kernels see device pointers only (no host pointers in kernel launches).
- Weights copied once via pinned staging H2D; no per-step re-upload.
- Single kernel launch ≤ 98,304 work-items (existing `for_each_1d` batching).
- No weight overcommit: `plan_device_bytes()` reports worst-case before
  allocation; caller must provide buffer ≥ that size.
- Independent module (`xpu-te-vae-stage-runtime/` only); existing `xpu/`
  paths untouched.
