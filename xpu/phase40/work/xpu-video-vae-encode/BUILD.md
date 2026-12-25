# Build — xpu-video-vae-encode (Intel XPU / oneAPI)

Prerequisites (on the B70 build host, NOT accessed by this bot):
- Intel oneAPI 2026.2 (DPC++ `icpx`/`dpcpp`, level_zero or OpenCL GPU backend)
- oneDNN `dnnl` 2026.1 (optional; prototype builds without it)
- CMake ≥ 3.24, Ninja

## 1. Source oneAPI, then configure

```bash
source /opt/intel/oneapi/setvars.sh   # adjust path to your oneAPI 2026.2
cmake -S xpu-video-vae-encode -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_VAE_USE_ONEDNN=OFF            # ON once you add the dnnl fast path
ninja -C build -j$(nproc) xpu_video_vae_encode
```

`CMakeLists.txt` requests `-fsycl` for Intel compilers and optionally links `dnnl`.
If `find_package(SYCL)` fails, the `icpx`/`dpcpp` driver usually infers `-fsycl` from
`<sycl/sycl.hpp>` usage; add `-fsycl` to `CMAKE_CXX_FLAGS` manually if needed.

## 2. Build with oneDNN conv3d fast path (B70)

To use the oneDNN `convolution_forward` fast path, build with
`-DXPU_VAE_USE_ONEDNN=ON` (requires oneDNN 2026.1 found via `find_package(dnnl)`):

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
cmake -S xpu-video-vae-encode -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_VAE_USE_ONEDNN=ON
ninja -C build -j$(nproc) xpu_video_vae_encode
```

To also enable the XMX conv3d fast path, add `-DXPU_USE_XMX_KERNELS=ON` and
`-DXMX_KERNELS_DIR=/path/to/xpu-xmx-kernels`. Priority in `run_conv`:
oneDNN → XMX → scalar SYCL fallback.

## 3. XMX fast path (B70)

To delegate conv3d to `xpu-xmx-kernels::XmxKernels::conv3d_bf16`, build with
`-DXPU_USE_XMX_KERNELS=ON` and add `xpu-xmx-kernels/include` to the include path:

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
cmake -S xpu-video-vae-encode -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_USE_XMX_KERNELS=ON \
  -DXMX_KERNELS_DIR=/path/to/xpu-xmx-kernels
ninja -C build -j$(nproc) xpu_video_vae_encode
```

At runtime, set `schema.use_xmx = true` to enable the XMX conv3d fast path. Falls back
to scalar SYCL when `use_xmx == false` or `conv3d_bf16` reports an error.

## 4. Compile status (honest)

This environment has **no DPC++ compiler and no B70**, so the sources above have **not
been compiled here**. Treat `CMakeLists.txt` as a template: review the SYCL/oneDNN
include/library paths against your oneAPI 2026.2 installation, then compile on the B70
host. The pure-C++ planners (`src/enc_planners.cpp`) compile with any C++17 compiler
and are unit-testable without a GPU.

## 3. Parity test (offline harness)

`tools/parity_tool.cpp` (stubbed in CMakeLists) should:
1. Load the official MiniMax-H3 video VAE safetensors (public checkpoint).
2. Encode a synthetic / real clip with `VideoVaeEncoderXpu::encode_video_f32`.
3. Encode the same clip with a PyTorch/ComfyUI reference (your read-only venv) on CPU.
4. Report per-channel relL2 and max-abs diff; target ≤ 1e-4 (f32) for single-frame,
   ≤ ~3e-3 per layer, full-clip latent relL2 matching xuan's ComfyUI parity.

Test shapes: 512×768 and 1344×768, frame counts including 17k+5 keyframe/ref clips.

## 4. Integration into your xuan-XPU port

- Copy `xpu-video-vae-encode/` into your port tree (it is independent of `xpu/`).
- Build `libxpu_video_vae_encode.a` and link it into your encoder service.
- Call sequence: `load()` → `stage(queue)` → `encode_video_f32()` per clip → `release()`.
- Size device memory with `plan_memory_bytes()` before allocating your VMM pool.

No private files, keys, or internal paths are required or included.
