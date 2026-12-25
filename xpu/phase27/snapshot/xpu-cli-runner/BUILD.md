# Build — xpu-cli-runner (standalone CLI / end-to-end runner)

Prerequisites (host build machine; no B70 needed for host build):
- C++20 compiler (g++/clang++) for host code.
- All sibling xpu-* module tarballs extracted into the same parent directory
  (or set `XPU_MODULE_ROOT` env var to their location):
  - xpu-pipeline/ (item 33: pipeline skeleton + abstract interfaces)
  - xpu-pipeline-integration/ (item 46: pipeline integration + host modules)
  - xpu-missing-modules/ (item 35: tokenizer / sampler / muxer)
  - xpu-conditioning/ (item 40: conditioning)
  - xpu-preprocess/ (item 42: preprocess)
  - xpu-elementwise/ (item 44: elementwise)
- System ffmpeg binary (only needed at runtime for the mux step; not at compile).

## 1. Build host executable + test (C++20, compiles anywhere)

```bash
export XPU_MODULE_ROOT=/home/node/.orca/bots/bot-2   # adjust if elsewhere
cmake -S xpu-cli-runner -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_cli_runner xpu_cli_runner_test
./build/xpu_cli_runner_test
```

Or direct g++:

```bash
export XPU_MODULE_ROOT=/home/node/.orca/bots/bot-2
MOD=$XPU_MODULE_ROOT
g++ -O2 -std=c++20 -Wall -Wextra \
  -I $MOD/xpu-pipeline/include \
  -I $MOD/xpu-pipeline-integration/include \
  -I $MOD/xpu-missing-modules/include \
  -I $MOD/xpu-conditioning/include \
  -I $MOD/xpu-preprocess/include \
  -I $MOD/xpu-elementwise/include \
  -I xpu-cli-runner/include \
  xpu-cli-runner/src/cli_runner.cpp \
  xpu-cli-runner/src/main.cpp \
  xpu-cli-runner/tests/test_cli_runner.cpp \
  -o xpu_cli_runner_test
./xpu_cli_runner_test
```

## 2. Run CLI (host stub mode — validates orchestration flow, no GPU)

```bash
./build/xpu_cli_runner --model-dir ./weights --prompt "a video of a cat" \
  --ref-image ./ref/cat.jpg --steps 20 --output ./out.mp4
```

On host-only build, `run()` proceeds through tokenize/sampler/preprocess/
conditioning then stops at device-module stubs with a clear
"needs B70/SYCL" error. Exit code is 0 for partial success (flow validated).

## 3. Build B70 real-module mode (needs oneAPI DPC++ 2026.2 + Arc B70)

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI DPC++ 2026.2
cmake -S xpu-cli-runner -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_CLI_USE_REAL_MODULES=ON
ninja -C build -j$(nproc) xpu_cli_runner
```

Run on B70:

```bash
./build/xpu_cli_runner --model-dir ./weights --prompt "a video of a cat" \
  --use-real-modules --two-pass --1088p --output ./out.mp4
```

Device modules probe/plan on host; encode/decode stage() calls need B70/SYCL
and report "needs B70/SYCL device allocation" until real SYCL kernels are
filled in from the corresponding module tarballs.

## 4. Compile status (honest)

This environment has no g++/clang++ and no sycl, so the source has NOT been
compiled. It is written to compile with any C++20 compiler on a host machine.
The `sycl_compat.hpp` shim (from xpu-pipeline / xpu-pipeline-integration)
provides a minimal `sycl::queue` when `<sycl/sycl.hpp>` is unavailable, so the
headers compile without DPC++. On B70, replace host stubs with real SYCL module
prototypes from the corresponding xpu-* tarballs.

## 5. Integration into your environment (has g++ / B70)

1. Extract all xpu-* tarballs into one directory; set `XPU_MODULE_ROOT`.
2. Build + run `xpu_cli_runner_test` (validates CLI parsing + orchestration flow).
3. On B70, build with `-DXPU_CLI_USE_REAL_MODULES=ON` and run end-to-end
   two-pass 1088p; compare vs ComfyUI gold (relL2 ≤ 3e-3).
4. Use `--timeout SEC` for hard timeouts in batch/automation scenarios.
