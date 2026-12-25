# Build — xpu-addguide-reinject-sycl-kernels (Intel Arc Pro B70 / oneAPI DPC++ 2026.2 / oneDNN 2026.1)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- C++20 compiler (g++/clang++/icpx) for host reference + test (no GPU needed).
- Intel oneAPI 2026.2 (icpx/dpcpp) + oneDNN 2026.1 for SYCL device kernels
  (B70 only).

## 1. Build host reference + test (C++20, compiles anywhere)

```bash
cmake -S xpu-addguide-reinject-sycl-kernels -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_addguide_reinject_sycl_kernels_host \
         xpu_addguide_reinject_sycl_kernels_test
./build/xpu_addguide_reinject_sycl_kernels_test
```

Or direct:

```bash
g++ -O2 -std=c++20 -I xpu-addguide-reinject-sycl-kernels/include \
    xpu-addguide-reinject-sycl-kernels/src/kernels/reinject_kernels.cpp \
    xpu-addguide-reinject-sycl-kernels/src/kernels/xpu_common.cpp \
    xpu-addguide-reinject-sycl-kernels/tests/test_reinject_kernels.cpp \
    -o xpu_addguide_reinject_sycl_kernels_test
./xpu_addguide_reinject_sycl_kernels_test
```

## 2. Build SYCL device kernels (B70, oneAPI DPC++ 2026.2 / oneDNN 2026.1)

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-addguide-reinject-sycl-kernels -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_BUILD_SYCL=ON
ninja -C build -j$(nproc) xpu_addguide_reinject_sycl_kernels_sycl
```

On B70, replace the host reference stubs in `src/kernels/*` with real SYCL
device kernels:
- `reinject_kernels.cpp` → build_reinject_state, reinject_step,
  compute_mask_row_values, select_place_guide

## 3. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the SYCL device portions
are NOT compiled. Host C++20 reference implementations compile standalone; run
`./xpu_addguide_reinject_sycl_kernels_test` to validate mask row values,
reinject step, audio reinject on the host before porting kernels to B70.

## 4. Integration with item 25 (host layout) + item 33 (pipeline)

Per denoise step, after DiT forward produces model output:

```cpp
// Once per sample:
ReinjectKernels reinject(cfg);
reinject.build_reinject_state(q, video_t, video_h, video_w, audio_t,
                               keyframes, state, &err);

// Every denoise step:
reinject.reinject_step(q, state, sigma_v, sigma_a,
                        video_noise, io_video_x,
                        audio_noise, io_audio_x,
                        audio_in_sampler_carry_space, audio_scale, &err);

// Place AddGuide keyframe/audio guide into cond segment:
reinject.select_place_guide(q, kf, cond_latent, cond_t, cond_h, cond_w,
                             place_t, place_h, place_w, &err);
```

Do not modify existing `xpu/` paths; item 25/33 host drivers remain the entry
point, delegating to these kernels.
