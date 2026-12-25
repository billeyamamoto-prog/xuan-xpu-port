# xpu-te-vae-stage-runtime — xuan-XPU TE / VAE stage() host runtime (item 60)

Completes the `stage()` host runtime for four existing xuan-XPU standalone
modules on Intel Arc Pro B70 (oneAPI DPC++ 2026.2 / oneDNN 2026.1 / SYCL):

| Module | Existing dir | `stage()` completion |
|--------|-------------|----------------------|
| Qwen3-VL Text Encoder | `xpu-qwen3vl-encoder` | weights + activation workspace |
| Video VAE Encoder | `xpu-video-vae-encode` | conv/norm weights + latents mean/std |
| Audio VAE | `xpu-av-vd` | conv1d/conv_transpose1d weights + filters |
| Video VAE Decoder | `xpu-av-vd` | ViT3D weights (post_quant_conv, embedder, transformer, proj_out) |

## What stage() does

Each `stage(queue&, void* device_buffer, size_t device_bytes, err*)`:

1. Validates the caller's device buffer (non-null, ≥ `plan_device_bytes()`).
2. Sub-allocates the single device buffer into per-tensor device views
   (256-byte aligned, weights first, then activation workspace).
3. Allocates one pinned host staging buffer (max single tensor size).
4. Issues one `q.memcpy` per weight tensor: host → pinned staging → device.
5. `q.wait()` to drain; sets `staged_ = true`.

Kernels see device pointers only. Weights are copied once (no per-step
re-upload). Single kernel launch ≤ 98,304 work-items (existing `for_each_1d`
batching in each module's `sycl_kernels.cpp`). No weight overcommit.

## Files

```
DESIGN.md           # design: sub-allocator, pinned staging, per-module stage()
include/
  stage_runtime.hpp  # unified public API: StageContext, PinnedStaging,
                     # stage_weights, stage_* for all 4 modules
  sycl_compat.hpp    # minimal SYCL subset / host-only stubs
src/
  stage_runtime.cpp  # complete stage() implementations
tests/
  test_stage_runtime.cpp  # host unit test (sub-allocator, staging, error paths)
CMakeLists.txt       # host-only + SYCL (B70) targets
BUILD.md             # build instructions (host + B70)
BENCHMARK.md         # benchmark plan
README.md            # this file
```

## Build

Host-only (C++20, no GPU — uses `sycl_compat.hpp` stubs):

```bash
g++ -O2 -std=c++20 -I include \
    src/stage_runtime.cpp tests/test_stage_runtime.cpp \
    -o test_stage_runtime
./test_stage_runtime
```

B70 SYCL (oneAPI DPC++ 2026.2):

```bash
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -O3 -std=c++20 -I include \
    src/stage_runtime.cpp \
    -o xpu_te_vae_stage_runtime
```

## Compile status (honest)

No DPC++ compiler / Arc B70 in this environment. Host C++20 path compiles
standalone via `sycl_compat.hpp` stubs. SYCL path links each existing module's
`src/sycl_kernels.cpp` on B70. **Not compiled here.**

## Safety

- Independent module (`xpu-te-vae-stage-runtime/` only); no edits to existing
  `xpu/` paths, no edits to dense/p10/TE fallback.
- Device pointers only in kernels; pinned staging H2D once per tensor.
- Apache-2.0 derivative of xuan's TE/VAE codec designs. Public info only.
- No ComfyUI code copied; no private files/keys/personal data.

## Attribution

Original code, Apache-2.0, derivative of xuan's (MiniMax-H3) TE/VAE codec
designs and ComfyUI architecture semantics (architecture facts only; no
ComfyUI source copied).
