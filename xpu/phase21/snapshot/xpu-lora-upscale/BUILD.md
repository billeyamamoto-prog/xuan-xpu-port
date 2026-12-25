# Build — xpu-lora-upscale (Intel Arc B70 / oneAPI DPC++ 2026.2)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- C++20 compiler (g++/clang++/icpx) for host probe/slab-planning (no GPU needed).
- Intel oneAPI 2026.2 (icpx/dpcpp) for SYCL device kernels.

## 1. Build

Host probe/slab-planning (C++20, compiles anywhere):

```bash
cmake -S xpu-lora-upscale -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_lora_upscale
```

Or direct:

```bash
g++ -O3 -std=c++20 -I xpu-lora-upscale/include \
    xpu-lora-upscale/src/lora_fold_xpu.cpp \
    xpu-lora-upscale/src/upscaler_3d_xpu.cpp \
    -o xpu_lora_upscale_host
```

SYCL device kernels (B70, oneAPI 2026.2):

```bash
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -O3 -std=c++20 \
  -I xpu-lora-upscale/include \
  xpu-lora-upscale/src/lora_fold_xpu.cpp \
  xpu-lora-upscale/src/upscaler_3d_xpu.cpp \
  -o xpu_lora_upscale  # or link into your xuan-XPU pipeline
```

## 2. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the SYCL device portions
are NOT compiled. Host-side probe/slab-planning is standard C++20 and compiles
standalone; the device kernels (dequant/unrotate/accumulate/requant for LoRA
fold; denorm/patch-embed/3D conv/pixel_shuffle for Stage C) are compile-checked
skeletons whose device bodies must be filled in on B70.

## 3. Integration into xuan-XPU pipeline (item 33)

Per denoise step / pass:

```cpp
xpu_lora_upscale::LoRAFolderXpu lora;
lora.probe_dit_options(dit_safetensors, num_layers, blocks, &err);
// once per LoRA switch:
lora.fold_inplace(q, targets, strength, stream, &err);
// Stage C, once per two-pass (B1 -> C -> B2):
xpu_lora_upscale::LatentUpscaler3DXpu up;
up.load_and_probe(upscaler_safetensors, &err);
auto budget = up.estimate_vram_budget(batch, latent_t, in_h, in_w, out_h, out_w);
up.stage_to_vmm(pool, max_batch, max_t, max_in_h, max_in_w,
                max_out_h, max_out_w, stream, &err);
up.upscale_gpu(d_in_ncthw, d_out_ncthw, batch, t, in_h, in_w,
               out_h, out_w, stream, &err);
```

Fallback: keep existing dense/p10 paths; this module is independent and selected
via `use_lora` / `use_stage_c` flags. Do not modify existing xpu/ paths.
