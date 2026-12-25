# Build — xpu-conditioning (Intel Arc Pro B70 / oneAPI DPC++ 2026.2)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- C++20 compiler (g++/clang++/icpx) for host reference + test (no GPU needed).
- Intel oneAPI 2026.2 (icpx/dpcpp) for SYCL device kernels (B70 only).

## 1. Build host reference + test (C++20, compiles anywhere)

```bash
cmake -S xpu-conditioning -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_conditioning_host xpu_conditioning_test
```

Or direct:

```bash
g++ -O2 -std=c++20 -I xpu-conditioning/include \
    xpu-conditioning/src/conditioning_xpu.cpp \
    xpu-conditioning/src/test_conditioning.cpp \
    -o xpu_conditioning_test
./xpu_conditioning_test
```

## 2. Build SYCL device kernels (B70, oneAPI DPC++ 2026.2)

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-conditioning -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_BUILD_SYCL=ON
ninja -C build -j$(nproc) xpu_conditioning_sycl
```

On B70, replace the host reference stubs in `src/conditioning_xpu.cpp` with real
SYCL device kernels that read device pointers only (see DESIGN.md §8 safety rules).

## 3. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the SYCL device portions
are NOT compiled. Host C++20 reference implementations compile standalone; run
`./xpu_conditioning_test` to validate bf16 RNE, GEMM rounding, RMSNorm, QK RoPE,
condition_proj on the host before porting kernels to B70.

## 4. Integration into xuan-XPU pipeline (item 33)

Per denoise step, conditioning runs once per sample before DiT blocks:

```cpp
xpu_conditioning::ConditioningModuleXpu cond;
cond.load_weights(cond_safetensors, cfg, weight_arena, q, &err);
// per sample:
cond.forward_time_embedder(t_dev, M, t_emb_bf16, ws, q, &err);
cond.forward_condition_proj(text_in_bf16, L, cond_bf16, q, &err);
cond.forward_token_refiner(cond_bf16, L, text_out_bf16, ws, q, &err);
cond.forward_video_patch_embed(video_f32, T, H, W, vid_tokens_bf16, q, &err);
cond.forward_audio_patch_embed(audio_f32, Ta, aud_tokens_bf16, q, &err);
cond.forward_qk_rmsnorm_rope(qkv_bf16, S, H, D, rot_dim, cos, sin, eps, q, &err);
```

Fallback: keep existing ComfyUI/torch conditioning path; this module is
independent and selected via `use_xpu_conditioning` flag. Do not modify existing
xpu/ paths.
