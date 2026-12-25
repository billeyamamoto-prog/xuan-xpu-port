# Build — xpu-pipeline (Intel Arc B70 / oneAPI DPC++ 2026.2)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- C++20 compiler (g++/clang++/icpx) for the host skeleton (no GPU needed).
- Intel oneAPI 2026.2 (icpx/dpcpp) only if you link real SYCL module
  implementations; the stubs need no GPU.

## 1. Build

Host-only skeleton (C++20, compiles anywhere, exercises orchestration flow):

```bash
cmake -S xpu-pipeline -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_PIPELINE_USE_REAL_MODULES=OFF
ninja -C build -j$(nproc) xpu_pipeline
```

Or direct:

```bash
g++ -O3 -std=c++20 -I xpu-pipeline/include \
    xpu-pipeline/src/xpu_pipeline.cpp \
    xpu-pipeline/src/module_stubs.cpp \
    -o xpu_pipeline_host
```

With real modules (B70, oneAPI 2026.2):

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-pipeline -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_PIPELINE_USE_REAL_MODULES=ON \
  -DXPU_PIPELINE_MODULE_DIR=/path/to/module/tarballs
ninja -C build -j$(nproc) xpu_pipeline
```

## 2. Compile status (honest)

Host C++ (xpu_pipeline.cpp, module_stubs.cpp, headers) is standard C++20 and
compiles without a GPU. The SYCL device bodies live in the per-module
prototypes (items 17/23/25/26/27/30/31) and must be validated on B70 with
oneAPI DPC++ 2026.2.

## 3. Integration into xuan-XPU port

```cpp
xpu_pipeline::Pipeline pipe;
pipe.configure(cfg, &err);
// inject real modules (built from their tarballs):
pipe.set_text_encoder(std::make_unique<xpu_qwen3vl::Qwen3VLEncoderXpu>());
pipe.set_video_vae(std::make_unique<xpu_video_vae::VideoVaeEncoderXpu>());
pipe.set_audio_vae(...);
pipe.set_dit(...);
pipe.set_attention(...);
pipe.set_fusion(...);
pipe.set_sampler(...);
pipe.set_mux(...);
pipe.prepare(&err);
pipe.run(prompt, result, &err);
```

Each module is independent; add them one at a time and verify parity against
ComfyUI/torch before enabling the next. Do not modify existing xpu/ paths.
