# Build — xpu-audio-vae-encode (MiniMaxAudioVAE DAC encoder)

Prerequisites (host build machine; no B70 needed for host build):
- C++20 compiler (g++/clang++) for host code + test (no GPU needed).
- Intel oneAPI 2026.2 (icpx/dpcpp) + oneDNN 2026.1 for SYCL device kernels
  (B70 only).

## 1. Build host library + test (C++20, compiles anywhere)

```bash
cmake -S xpu-audio-vae-encode -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_audio_vae_encode_host xpu_audio_vae_encode_test
./build/xpu_audio_vae_encode_test
```

Or direct g++:

```bash
g++ -O2 -std=c++20 -Wall -Wextra \
  -I xpu-audio-vae-encode/include \
  xpu-audio-vae-encode/src/sycl_kernels.cpp \
  xpu-audio-vae-encode/src/audio_vae_encode_xpu.cpp \
  xpu-audio-vae-encode/tests/test_audio_vae_encode.cpp \
  -o xpu_audio_vae_encode_test
./xpu_audio_vae_encode_test
```

Python reference (stdlib only):

```bash
python3 xpu-audio-vae-encode/python/audio_vae_encode_ref.py
```

## 2. XMX fast path (B70)

To delegate conv1d/conv_transpose1d/snake to `xpu-xmx-kernels::XmxKernels`
(`conv1d_bf16`, `conv_transpose1d_bf16`, `snake_bf16`), build with
`-DXPU_USE_XMX_KERNELS=ON` and add `xpu-xmx-kernels/include` to the include path:

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
cmake -S xpu-audio-vae-encode -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_USE_XMX_KERNELS=ON \
  -DXMX_KERNELS_DIR=/path/to/xpu-xmx-kernels
ninja -C build -j$(nproc) xpu_audio_vae_encode_host xpu_audio_vae_encode_test
```

At runtime, set `cfg.use_xmx = true` to enable the XMX fast path for conv/snake ops.
RVQ/AttNProjection stay FP32 scalar (per handoff). Falls back to scalar SYCL when
`use_xmx == false` or any XMX call reports an error.

## 3. Build SYCL device kernels (B70, oneAPI DPC++ 2026.2 / oneDNN 2026.1)

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-audio-vae-encode -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_BUILD_SYCL=ON
ninja -C build -j$(nproc) xpu_audio_vae_encode_sycl
```

On B70, replace the host reference stubs in `src/sycl_kernels.cpp` with real
SYCL/oneDNN device kernels:
- `src/sycl_kernels.cpp` → conv1d/downsample/upsample kaiser/snake_beta/AMPBlock/RVQ/AttnProjection

oneDNN 2026.1 conv1d / matmul primitives support FP32, matching the host
reference.

## 3. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the SYCL device portions
are NOT compiled. `probe()`, `encode_workspace_bounds()`, `check_workspace_bounds()`
and `plan_device_bytes()` are standard C++20 and compile standalone; run
`./xpu_audio_vae_encode_test` to validate bounds safety on the host before
porting kernels to B70.

## 4. Integration into xuan-XPU port

```cpp
xpu_audio_vae_encode::AudioVaeEncoderXpu enc;
enc.probe("audio_vae_encode.safetensors", &err);
auto bounds = xpu_audio_vae_encode::encode_workspace_bounds(batch, 2, T_samples, enc.config());
size_t wsb = enc.plan_device_bytes(batch, 2, T_samples);
// allocate ONE device buffer from your VmmPool (item 60 pattern)
enc.stage(q, device_buffer, wsb, &err, &bounds);
// Bounds safety check before any kernel launch:
if (!xpu_audio_vae_encode::check_workspace_bounds(workspace_bytes, bounds, &err)) { ... }
enc.encode(d_waveform, d_latent_out, batch, 2, T_samples, d_workspace, workspace_bytes, &err);
enc.release();
```

Round-trip with xpu-av-vd item 27 decode:
```cpp
// encode
enc.encode(d_waveform, d_latent, batch, 2, T_samples, d_ws, ws_bytes, &err);
// decode (xpu-av-vd AudioVaeXpu)
xpu_av_vd::AudioVaeXpu dec;
dec.probe("audio_vae_decode.safetensors", &err);
dec.decode(d_latent, d_waveform_out, batch, 2, Ta, d_ws2, ws2_bytes, &err);
```
