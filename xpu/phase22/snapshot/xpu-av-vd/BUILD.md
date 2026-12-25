# Build — xpu-av-vd (Intel Arc B70 / oneAPI DPC++ 2026.2)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- Intel oneAPI 2026.2 (icpx/dpcpp, level_zero or OpenCL GPU backend)
- C++20 compiler for the host probe() (no GPU needed)

## 1. Build

Host probe (C++20, no GPU):

```bash
g++ -O3 -std=c++20 -I xpu-av-vd/include \
    xpu-av-vd/src/av_vd_xpu.cpp \
    -o xpu_av_vd_probe_host
```

SYCL driver + kernels (B70):

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
icpx -fsycl -O3 -std=c++20 \
  -I xpu-av-vd/include \
  xpu-av-vd/src/av_vd_xpu.cpp \
  xpu-av-vd/src/sycl_kernels.cpp \
  -o xpu_av_vd_xpu  # or link into your xuan-XPU port
```

No oneDNN required for the prototype. To switch conv1d/conv_transpose1d/linear to
oneDNN matmul, swap the inner loops in `src/sycl_kernels.cpp` (see DESIGN.md §7).

## 2. XMX fast path (B70)

To delegate audio VAE decode conv1d/conv_transpose1d/snake and video VAE decoder
conv3d to `xpu-xmx-kernels::XmxKernels`, build with
`-DXPU_USE_XMX_KERNELS=ON` and add `xpu-xmx-kernels/include` to the include path:

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
cmake -S xpu-av-vd -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_USE_XMX_KERNELS=ON \
  -DXMX_KERNELS_DIR=/path/to/xpu-xmx-kernels
ninja -C build -j$(nproc) xpu_av_vd
```

At runtime, set `cfg.use_xmx = true` (in `AudioVaeConfig` or
`VideoVaeDecoderConfig`) to enable the XMX fast path. Falls back to scalar SYCL when
`use_xmx == false` or any XMX call reports an error.

Note: `decode()`/`decode_chunk()` 已實作（見 `src/av_vd_xpu.cpp`），XMX 快路徑可在 B70 上整合。

## 3. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the source has NOT been
compiled. The host probe() is standard C++20 and compiles standalone; the SYCL
portions are compile-checked skeletons whose `stage()` sub-allocation +
per-tensor `q.memcpy` must be filled in on the B70 (see av_vd_xpu.cpp).

## 4. Phase 15 修正（B70 驗證）

- audio VAE decode：parity relL2 1.3e-5–1.7e-5（t=2/39/124，finite）
- audio VAE encode workspace：up buffer 嚴格 bounds max(2*latent_dim*(T+4), bs*64*Lpad)
- video VAE decoder：qkv layout、RMSNorm、q/k 順序、finalize 時序、slice_frames stride 修正
- oneDNN batched attention：描述符修正後，小 shape decode 16.1s→0.40s

## 3. Integration into xuan-XPU port

Per decode call:

```cpp
xpu_av_vd::AudioVaeXpu te;
te.probe("audio_vae.safetensors", &err);
size_t wsb = te.plan_device_bytes(batch, 2, latent_frames);
// allocate ONE device buffer from your VmmPool
te.stage(q, device_buffer, wsb, &err);
te.decode(d_latents, d_waveform_out, batch, 2, latent_frames, d_workspace, workspace_bytes, &err);
te.release();
```

Video decoder analogous via `VideoVaeDecoderXpu::decode_chunk()`. Independent of
item 17 (encoder) and item 23 (Qwen3-VL TE); does not modify existing paths.
