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

## 2. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the source has NOT been
compiled. The host probe() is standard C++20 and compiles standalone; the SYCL
portions are compile-checked skeletons whose `stage()` sub-allocation +
per-tensor `q.memcpy` must be filled in on the B70 (see av_vd_xpu.cpp TODO).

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
