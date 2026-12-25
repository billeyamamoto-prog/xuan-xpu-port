# Build — xpu-missing-modules (host C++20, no GPU required)

These four modules complete the standalone XPU pipeline (item 33): tokenizer,
sampler scheduler, muxer, weight conversion. None needs a GPU/DPC++/B70 to build
or run; the muxer needs system ffmpeg at runtime only.

## 1. Build

```bash
cmake -S xpu-missing-modules -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc)
```

Binaries: `tokenize`, `sample_schedule`, `muxer`, `convert_weights` in `build/`.

Or direct:

```bash
g++ -O3 -std=c++20 -I xpu-missing-modules/include \
    xpu-missing-modules/src/tokenizer.cpp \
    xpu-missing-modules/tools/tokenize_main.cpp \
    -o tokenize
# similarly for sample_schedule (src/sampler.cpp), muxer (src/muxer.cpp),
# convert_weights (src/weight_converter.cpp)
```

Python prototypes (no build needed):
- python/tokenizer.py, sampler.py, muxer.py, weight_converter.py
- weight_converter.py needs numpy.

## 2. Compile status

This environment has no compiler; the host C++20 sources are written to be
compiler-agnostic and compile on any C++20 toolchain. No SYCL/DPC++/B70 needed.

## 3. Integration into xuan-XPU pipeline

- Tokenizer: `QwenTokenizer::encode(prompt, token_ids)` -> feed `token_ids`
  to the Qwen3-VL TE (item 23).
- Sampler: `SamplerScheduler::build_schedule` + `sample(...)` with a
  `StepVelocityFn` that runs the DiT forward (item 33 pipeline step_fn).
- Muxer: `Muxer::mux(video_rgb, audio_pcm, out_path)` at the end of Stage D.
- Weight conversion: run `convert_weights` once offline to produce tiled
  safetensors + meta.json; the XPU runtime stages them directly
  (item 33 `stage()` reads the tiled layout).

Do not modify existing xpu/ paths.
