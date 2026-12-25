# Build — xpu-pipeline-integration (host C++20, no GPU, no DPC++, no B70)

## Prerequisites (host build machine; no B70 needed)

- C++20 compiler (g++/clang++) for host code.
- All sibling xpu-* module tarballs extracted into the same parent directory
  (or set `XPU_MODULE_ROOT` env var to their location):
    - xpu-pipeline/        (item 33: pipeline skeleton + abstract interfaces)
    - xpu-missing-modules/ (item 35: tokenizer / sampler / mux / weight conversion)
    - xpu-conditioning/    (item 40: exact-bf16 conditioning)
    - xpu-preprocess/      (item 42: ref media preprocess + prompt tag)
    - xpu-elementwise/     (item 44: exact-bf16 elementwise + GEMM)
- System ffmpeg binary (only needed at runtime for the mux step; not at compile).

## 1. Build host integration library + test

```bash
export XPU_MODULE_ROOT=/home/node/.orca/bots/bot-2   # adjust if elsewhere
cmake -S xpu-pipeline-integration -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_pipeline_integration_host xpu_pipeline_integration_test
./build/xpu_pipeline_integration_test
```

Or direct g++:

```bash
export XPU_MODULE_ROOT=/home/node/.orca/bots/bot-2
MOD=$XPU_MODULE_ROOT
g++ -O2 -std=c++20 -Wall -Wextra \
  -I $MOD/xpu-pipeline/include \
  -I $MOD/xpu-missing-modules/include \
  -I $MOD/xpu-conditioning/include \
  -I $MOD/xpu-preprocess/include \
  -I $MOD/xpu-elementwise/include \
  -I xpu-pipeline-integration/include \
  xpu-pipeline-integration/src/host_modules.cpp \
  xpu-pipeline-integration/src/pipeline_integration_main.cpp \
  xpu-pipeline-integration/tests/test_integration.cpp \
  -o xpu_pipeline_integration_test
./xpu_pipeline_integration_test
```

## 2. Compile status (honest)

Pure host C++20. This environment has no g++/clang++ and no sycl, so the code
is **not compiled here**. It is written to compile with any C++20 compiler on a
host machine. The `sycl_compat.hpp` shim provides a minimal `sycl::queue` when
<sycl/sycl.hpp> is unavailable, so the elementwise/conditioning headers compile
without DPC++. On B70, replace host stubs with real SYCL module prototypes.

## 3. What runs on host vs. needs B70

| Pipeline stage | Host build | B70/SYCL needed |
|----------------|------------|-----------------|
| configure / prepare | ✅ (stub probe + stage) | — |
| tokenize (item 35) | ✅ real Qwen BPE | — |
| sampler schedule + euler (item 35) | ✅ real CPU | — |
| preprocess + packed layout (item 42) | ✅ real host C++ | — |
| conditioning (item 40) + elementwise (item 44) | ✅ real host C++20 reference | — |
| TE encode (item 23) | ❌ stub → "needs B70/SYCL" | item 23 |
| DiT forward (item 33 + 26/31) | ❌ stub → "needs B70/SYCL" | items 26/31 |
| VAE encode/decode (items 17/27) | ❌ stub → "needs B70/SYCL" | items 17/27 |
| attention (item 26) | ❌ stub → "needs B70/SYCL" | item 26 |
| fusion (item 31) | ❌ stub → "needs B70/SYCL" | item 31 |
| mux (item 35) | ✅ real (needs ffmpeg binary) | — |

On host-only build, `pipeline.run()` proceeds through tokenize/sampler/preprocess/
conditioning then stops at the first device-module stub with a clear
"needs B70/SYCL implementation" error. This validates the orchestration flow.

## 4. Integration into your environment (has g++ / B70)

1. Extract all xpu-* tarballs into one directory; set XPU_MODULE_ROOT.
2. Build + run `xpu_pipeline_integration_test` (validates orchestration flow).
3. On B70, replace each `Host*` stub with the real SYCL module prototype from the
   corresponding tarball, injecting via `Pipeline::set_*()`.
4. Replace `HostTokenizer`/`HostSampler`/`HostMux` with real item 35 implementations
   if you want full functionality (they already work on host).
5. Run end-to-end two-pass 1088p on B70; compare vs ComfyUI gold (relL2 ≤ 3e-3).
