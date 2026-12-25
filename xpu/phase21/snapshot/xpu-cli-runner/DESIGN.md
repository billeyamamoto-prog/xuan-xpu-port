# DESIGN — xpu-cli-runner: Standalone CLI / End-to-End Runner for xuan-XPU Pipeline

Standalone CLI / end-to-end runner that executes the full xuan-XPU generation
pipeline (tokenizer → TE → preprocess/conditioning → sampler → DiT → VAE → mux)
without depending on owner ComfyUI/torch at runtime. Public model weights only.

Original code, Apache-2.0, derivative of xuan src/app/h3_twopass_orchestrator.cpp
and xuan-XPU pipeline integration (item 46). Public information only.

PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20
compiles standalone with `g++ -std=c++20`; SYCL device bodies live in the
per-module prototypes. B70 verification by client.

Safety rules honoured: kernels see device pointers only; weights copied once via
pinned staging; single kernel ≤ 98,304 work-items (enforced by per-module
`for_each_1d` / `rows_per_launch`); no weight overcommit; independent module
(`xpu-cli-runner/` only); existing `xpu/` paths untouched (additive only).

---

## 1. Overview

```
xpu-cli-runner
├── include/cli_runner.hpp   CLIConfig + CLIRunner (parse, init, run, cleanup)
├── src/cli_runner.cpp       CLI arg parsing + runner implementation
├── src/main.cpp             entry point (CLIRunner::run_cli_main)
├── CMakeLists.txt / BUILD.md / BENCHMARK.md
├── tests/test_cli_runner.cpp (host unit tests: arg parsing, runner flow, timeout, VRAM)
└── python/cli_runner.py     (future: Python mirror, stdlib only)
```

The runner is a thin, typed wrapper around `xpu-pipeline-integration` (item 46):

- `CLIConfig` — all CLI parameters (model dir, prompts, ref media, AddGuide,
  ControlNet, generation, sampler, two-pass/1088p, fallback, output, runtime
  switches).
- `CLIRunner` — owns a `xpu_pipeline::Pipeline`, orchestrates
  `configure → inject modules → prepare → run → release`, with per-stage
  timing, VRAM estimation, timeout handling, and resource cleanup.
- Two modes:
  - **Host stub mode** (default): pure host C++20, no GPU. Device modules
    (TE/DiT/VAE/attention/fusion) are host stubs returning
    "needs B70/SYCL". Orchestration flow validated up to device boundary.
  - **B70 real module mode** (`-DXPU_CLI_USE_REAL_MODULES=ON`):
    injects P3 real-module adapters
    (`HostTextEncoderAdapter`/`HostAudioVaeAdapter`/`HostVideoVaeAdapter`)
    bound to a `sycl::queue`; device calls need oneAPI DPC++ 2026.2 + Arc B70.

---

## 2. CLI Parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--model-dir` | path | (required) | Directory containing model weights + tokenizer files |
| `--prompt` | text | (required) | Generation prompt |
| `--negative-prompt` | text | "" | Negative prompt |
| `--dit-model` | path | (optional) | DiT safetensors (int8 ConvRot) relative to model-dir |
| `--qwen-model` | path | (optional) | Qwen3-VL TE safetensors relative to model-dir |
| `--video-vae` | path | (optional) | video VAE safetensors relative to model-dir |
| `--audio-vae` | path | (optional) | audio VAE safetensors relative to model-dir |
| `--tokenizer-vocab` | path | (optional) | Qwen vocab.json relative to model-dir |
| `--tokenizer-merges` | path | (optional) | Qwen merges.txt relative to model-dir |
| `--ref-image` | path | (repeatable) | Reference image path |
| `--ref-video` | path | (repeatable) | Reference video path |
| `--ref-audio` | path | (repeatable) | Reference audio path |
| `--ref-image-size` | match\|max | match | Ref resize mode |
| `--addguide-frame-idx` | int32 | 0 | AddGuide frame index (enables image guide) |
| `--addguide-audio-guide` | int32 | 0 | Ref audio latent length (enables audio guide) |
| `--controlnet-hint` | path | (optional) | Control hint image/latent path |
| `--controlnet-scale` | float | 1.0 | ControlNet hint strength |
| `--width` | int32 | 1344 | Output width |
| `--height` | int32 | 768 | Output height (1088 if `--1088p`) |
| `--frames` | int32 | 124 | Frame count (snaps to 17k+5 series) |
| `--seed` | int32 | 42 | Random seed |
| `--steps` | int32 | 20 | Euler sampler steps |
| `--sampler` | text | euler | Sampler name |
| `--res-multistep` | flag | off | Resolution multistep sampling |
| `--two-pass` | flag | off | Two-pass (544p → upscale → 1088p) |
| `--1088p` | flag | off | Final pass at 1088p height |
| `--allow-fallback` | flag | off | Fall back to ComfyUI/torch on module failure |
| `--output` | path | /tmp/xpu_cli_runner_out.mp4 | Output MP4 path |
| `--audio-output` | path | (optional) | WAV sidecar path |
| `--use-real-modules` | flag | off | B70: inject P3 real-module adapters |
| `--no-fusion` | flag | off | Disable item 31 fusion kernels |
| `--no-longctx` | flag | off | Disable item 30 long-context attention |
| `--no-timings` | flag | off | Suppress per-stage timing output |
| `--no-vram` | flag | off | Suppress VRAM estimate output |
| `--no-errors` | flag | off | Suppress error detail output |
| `--timeout` | int32 | 0 | Hard timeout seconds (0 = none) |
| `--help` | flag | — | Print usage and exit |

All model paths are resolved relative to `--model-dir`. No private paths, keys,
or personal data are embedded.

---

## 3. Module Injection Modes

### Host stub mode (default, `-DXPU_CLI_USE_REAL_MODULES=OFF`)

Injects `build_and_inject_host_modules()` from item 46:
- Tokenizer (item 35): real Qwen BPE host implementation.
- Sampler (item 35): real CPU-side Euler dual-clock scheduler.
- Mux (item 35): real host muxer (needs ffmpeg binary at runtime for MP4).
- TE / VideoVAE / AudioVAE / DiT / Attention / Fusion: host stubs that return
  "needs B70/SYCL" on device calls.

`pipeline.run()` proceeds through tokenize/sampler/preprocess/conditioning then
stops at the first device-module stub with a clear error. This validates the
orchestration flow (configure → prepare → run → release) without a GPU.

### B70 real module mode (`-DXPU_CLI_USE_REAL_MODULES=ON`, `--use-real-modules`)

Binds a `sycl::queue` and injects P3 real-module adapters from
`xpu-pipeline-integration/include/host_modules.hpp`:
- `HostTextEncoderAdapter` → `xpu_qwen3vl::Qwen3VLEncoderXpu` (item 23)
- `HostAudioVaeAdapter` → `xpu_av_vd::AudioVaeXpu` (item 27)
- `HostVideoVaeAdapter` → `xpu_vae::VideoVaeEncoderXpu` (item 17)

Device modules probe/plan on host; `encode/decode` stage() calls need B70/SYCL
and report "needs B70/SYCL device allocation" until real SYCL kernels are
filled in. The pipeline's `bind_queue()` wires the SYCL queue for
`sycl::malloc_device` and VmmStagingAllocator init (P1 pattern from item 60).

---

## 4. Pipeline Stages & Timing

`PipelineResult.stage_ms[5]` maps to the five orchestration stages:

| Index | Stage | Description |
|-------|-------|-------------|
| 0 | A | Configure (PipelineConfig build + module injection) |
| 1 | B1 | Prepare (probe + stage weights, single device copy each) |
| 2 | C | Run (sampler loop: DiT forward → velocity → Euler step) |
| 3 | B2 | Two-pass second pass (if `--two-pass`) |
| 4 | D | Mux / finalize (MP4/WAV output via item 35 muxer) |

`CLIRunner::run()` prints `[timings]` per stage and `[vram]` budget/peak
estimate when enabled. Errors are printed as `[error]` with detail.

---

## 5. Error Handling / Timeout / Resource Cleanup

- **Error handling**: Every pipeline step returns `bool` with `std::string* err`.
  Errors are propagated to `CLIResult.error` and printed to stderr on failure.
  Host stub errors ("needs B70/SYCL") are treated as partial success for host
  validation (orchestration flow verified up to device boundary).
- **Timeout**: `--timeout SEC` runs `pipeline.run()` on a `std::thread`; if the
  deadline passes, the thread is detached (cannot be stopped portably) and the
  runner returns a timeout error. Resources allocated before timeout are freed
  in `cleanup()`.
- **Resource cleanup**: `CLIRunner::~CLIRunner()` calls `cleanup()` which calls
  `pipeline_->release()`, freeing all modules and device buffers. VMM arena
  sub-allocations follow the item 60 plan/allocate/release pattern.
- **No overcommit**: VRAM budget checked in `PipelineConfig.vram_budget_mib`
  (default 32768 MiB for B70 32 GB); modules sub-allocate from a single
  pre-allocated device buffer via VMM (P1 wiring).

---

## 6. Two-Pass / 1088p

- `--two-pass`: enables two-pass generation (544p pass B1 → latent upscale →
  1088p pass B2). `PipelineConfig.pass2_*` fields control pass 2 parameters.
- `--1088p`: sets output height to 1088 and pass 2 steps to 4 (denoise 0.5).

---

## 7. Integration with Existing Modules

| Existing module | Role in CLI runner |
|-----------------|--------------------|
| item 33 `xpu-pipeline` | Pipeline orchestrator (abstract interfaces + PipelineConfig/Result) |
| item 35 `xpu-missing-modules` | Tokenizer / sampler / muxer (real host implementations) |
| item 40 `xpu-conditioning` | Exact-bf16 conditioning + GEMM rounding |
| item 42 `xpu-preprocess` | Ref media preprocess + prompt tag + packed layout |
| item 44 `xpu-elementwise` | Exact-bf16 elementwise + bit-exact GEMM |
| item 46 `xpu-pipeline-integration` | `build_and_inject_host_modules()`, `run_integration()` |
| items 17/23/27 (P3 adapters) | Real TE / VideoVAE / AudioVAE adapters (B70 mode) |
| item 50 `xpu-xmx-kernels` | XMX fast path for fusion/down_proj GEMMs (via `use_fusion`) |
| item 31 `xpu-fusion` | Fusion kernels (MLP SwiGLU, GEMM+residual, down_proj) |
| item 30 `xpu-longctx` | Long-context Q-chunked flash attention |
| item 58 `xpu-controlnet` | ControlNet control hint support |
| item 25 `xpu-addguide-multiref` | AddGuide / denoise mask / multi-reference input |

No existing `xpu/` path is modified. The CLI runner is a new independent module
that depends additively on `xpu-pipeline-integration`.

---

## 8. Build

Host C++20 (no GPU needed):

```bash
export XPU_MODULE_ROOT=/home/node/.orca/bots/bot-2
cmake -S xpu-cli-runner -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_cli_runner xpu_cli_runner_test
./build/xpu_cli_runner_test
```

Direct g++:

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

B70 real-module mode:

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

---

## 9. Test Plan

Host unit tests (`tests/test_cli_runner.cpp`, compile/run anywhere):

| Test | What it checks |
|------|----------------|
| CLI argument parsing | minimal valid args; missing required fields rejected; all optional flags parsed |
| Frame snapping | `--frames` snaps to 17k+5 series (100→107, 124→124) |
| VRAM estimate | default 32768 MiB; custom budget respected |
| Runner init/run/cleanup (host stub) | init succeeds; run reaches device boundary ("needs B70/SYCL"); cleanup no crash |
| Timeout handling | run with short timeout does not crash |

B70 device tests (declared, skipped off-B70):

| Test | What it checks |
|------|----------------|
| End-to-end two-pass 1088p vs ComfyUI gold | relL2 ≤ 3e-3 video, ≤ 3e-3 audio |
| Each SYCL kernel launch ≤ 98,304 work-items | SYCL profiler / kernel inspector |
| Single weight copy via pinned staging; no overcommit | VRAM peak < 32 GiB budget |
| Timeout triggers within `--timeout SEC` | error returned, resources freed |

Acceptance: all host unit tests pass; orchestration flow completes without crash;
device-module stubs return clear "needs B70/SYCL" errors; B70 device tests meet
relL2/latency budgets when ported.

---

## 10. Deliverables

1. `DESIGN.md` (this file)
2. `include/cli_runner.hpp` — CLIConfig + CLIRunner public API
3. `src/cli_runner.cpp` — CLI arg parsing + runner implementation
4. `src/main.cpp` — entry point
5. `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md`
6. `tests/test_cli_runner.cpp` — host unit test driver

---

## 11. Attribution

Original code, Apache-2.0, derivative of xuan's standalone modules
(https://github.com/yixuzang01-design/xuan) and xuan-XPU pipeline integration
(item 46). Public information only; no ComfyUI code copied; no private
files/keys/personal data.
