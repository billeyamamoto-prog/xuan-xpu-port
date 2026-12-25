# DESIGN — xuan-XPU Unified Build / Validation Harness + Parity Test Scripts

Unified harness to build, smoke-test, and parity-test all delivered xuan-XPU
standalone modules in an environment with a compiler / Intel Arc B70 / oneAPI
2026.2. Pure host shell + Python; no DPC++ / B70 needed to author or run the
host portions; SYCL device tests are declared and skipped gracefully on hosts
without the toolchain.

Original code, Apache-2.0. Public information only; no private paths/keys/
personal data; does not modify existing `xpu/` paths.

## 1. Scope — Modules Covered

| # | Module | tarball | Item | Build kind | Test kind | Needs public weights? | Needs ComfyUI gold? | Needs B70/SYCL? |
|---|--------|---------|------|------------|-----------|----------------------|---------------------|-----------------|
| 1 | video VAE encode | xpu-video-vae-encode.tar.gz | 17 | C++ host + SYCL | smoke + parity (latent vs gold) | yes (VAE weights) | yes | device test only |
| 2 | audio VAE + video VAE decoder | xpu-av-vd.tar.gz | 27 | C++ host + SYCL | smoke + parity | yes | yes | device test only |
| 3 | Qwen3-VL text encoder | xpu-qwen3vl-encoder.tar.gz | 23 | C++ host + SYCL | smoke + parity (embed vs gold) | yes (TE weights) | yes | device test only |
| 4 | bf16 attention | xpu-bf16-attn.tar.gz | 26 | SYCL | parity (attn vs torch SDPA) | no (synthetic QKV) | yes | device test only |
| 5 | AddGuide / multiref | xpu-addguide-multiref.tar.gz | 25 | C++ host + Python | smoke (packed layout) | no | yes | host |
| 6 | long-context two-pass | xpu-longctx.tar.gz | 30 | C++ host + SYCL | smoke (chunked attn) | no | yes | device test only |
| 7 | fusion kernels | xpu-fusion.tar.gz | 31 | SYCL | parity (MLP vs torch) | no | yes | device test only |
| 8 | pipeline skeleton | xpu-pipeline.tar.gz | 33 | C++ host | orchestration flow | no | no | host |
| 9 | missing modules | xpu-missing-modules.tar.gz | 35 | C++ host + Python | smoke (tokenize/sample/mux/convert) | no (synthetic vocab) | no | host (mux needs ffmpeg) |
| 10 | LoRA / Turbo + Stage C | xpu-lora-upscale.tar.gz | 37 | C++ host + SYCL | smoke (fold probe + slab plan) | yes (DiT + upscaler weights) | yes | device test only |
| 11 | conditioning | xpu-conditioning.tar.gz | 40 | C++ host | unit (RNE/GEMM/RMSNorm/RoPE) | no (synthetic) | yes | host |
| 12 | preprocess | xpu-preprocess.tar.gz | 42 | C++ host + Python | unit (resize/sample/tags/layout) | no | yes | host |
| 13 | elementwise | xpu-elementwise.tar.gz | 44 | C++ host | unit (RNE/GEMM/RMSNorm/RoPE/SwiGLU) | no | yes | host |
| 14 | pipeline integration | xpu-pipeline-integration.tar.gz | 46 | C++ host + Python | orchestration configure/prepare/run/release | no (synthetic) | no | host |

Build kinds:
- **C++ host**: compiles with g++ -std=c++20, runs on host CPU. No GPU.
- **SYCL**: compiles with icpx -fsycl (oneAPI 2026.2), runs on B70. Skipped on hosts
  without icpx/B70.
- **Python**: runs with python3, stdlib only (or ffmpeg binary at runtime for mux).

Test kinds:
- **smoke**: module loads/probes/stages without error on synthetic or minimal input.
- **parity**: module output compared against ComfyUI/torch gold (owner venv,
  read-only) within a relL2 / max-abs-diff budget.
- **unit**: self-contained host unit test (no external gold needed).
- **orchestration**: pipeline configure → prepare → run → release flow.

## 2. Harness Architecture

```
xpu-validation-harness/
├── README.md                 # how to run
├── DESIGN.md                 # this file
├── config/
│   └── modules.yaml          # per-module build/test metadata (skip rules, budgets)
├── scripts/
│   ├── xpu-harness           # main entry (Python), discover/build/test/report
│   ├── build_module.sh       # per-module build wrapper (host C++20 / SYCL)
│   ├── run_host_tests.sh     # run host unit/smoke tests for one module
│   ├── run_sycl_tests.sh     # run SYCL device tests on B70 (stubbed/skipped off-B70)
│   └── report.py             # render result table (markdown/JSON)
├── python/
│   ├── harness_core.py       # core orchestration (discover, build, test, skip, log)
│   └── parity_check.py       # compare module output vs ComfyUI gold (relL2 budget)
├── fixtures/
│   └── synthetic_*.json      # tiny synthetic inputs for smoke tests (committed)
└── results/                  # run outputs (logs, JSON, markdown report)
```

### 2.1 module discovery

The harness scans `$XPU_HARNESS_ROOT` (default: parent dir of this harness) for
directories matching `xpu-*`. Each module dir must contain either:
- `CMakeLists.txt` (build via cmake), or
- `BUILD.md` (documented manual build), or
- `tests/` or `python/` with a runnable test.

Modules without any build/test artifact are reported as "no build/test found"
(skip, not crash).

### 2.2 per-module metadata (config/modules.yaml)

Each module entry declares:
- `name`, `tarball`, `item`, `description`
- `build`: `host` / `sycl` / `python` / `none`
- `test`: `host` / `sycl` / `python` / `orchestration` / `none`
- `needs_weights`: bool (public model weights path required)
- `needs_gold`: bool (ComfyUI/torch gold required for parity)
- `needs_b70`: bool (SYCL device test requires B70)
- `timeout_s`: per-test timeout
- `relL2_budget`, `max_abs_diff_budget`: parity thresholds
- `skip_if`: conditions under which to skip (no compiler, no B70, no weights,
  no gold, no ffmpeg)

### 2.3 skip conditions (never crash)

- No C++20 compiler → skip all C++ host/SYCL builds, run Python tests only.
- No icpx/oneAPI → skip SYCL builds/tests (report "skipped: no SYCL toolchain").
- No B70 device → skip SYCL device execution (report "skipped: no B70").
- No public weights → skip parity tests needing weights (report "skipped: no
  weights"; smoke/synthetic tests still run).
- No ComfyUI gold → skip parity-vs-gold (report "skipped: no gold").
- No ffmpeg binary → skip mux test only.
- Missing module dir → skip module.

Every skip is logged with a reason; the harness continues to the next module.

### 2.4 result table

Columns: module | item | build | test | status | detail | time_s | log
Statuses: PASS / FAIL / SKIP / ERROR / NOT_FOUND

The harness writes `results/results.json` and `results/REPORT.md`.

## 3. Entry Points

### 3.1 Main harness (Python)

```bash
python3 xpu-validation-harness/python/harness_core.py \
    [--root <modules_root>] [--out <results_dir>] \
    [--modules <mod1,mod2,...>] [--build host|sycl|python|all] \
    [--test host|sycl|python|orchestration|all] \
    [--timeout <seconds>] [--json] [--verbose]
```

Default: build+test all discoverable modules with host+python; SYCL tests are
declared but skipped off-B70.

### 3.2 Shell wrapper

```bash
./xpu-validation-harness/scripts/xpu-harness --all          # build+test everything
./xpu-validation-harness/scripts/xpu-harness --module xpu-conditioning --test host
./xpu-validation-harness/scripts/xpu-harness --report-only   # regenerate report from existing results
```

### 3.3 CMake (optional, host-only)

```bash
cmake -S xpu-validation-harness -B build && cmake --build build
```
Only compiles host-testable modules; SYCL modules are listed as external targets
to be built on B70 with `icpx -fsycl`.

## 4. Parity Test Method

For each module with a parity test, the harness:
1. Runs the module on a small synthetic/fixture input (or public weights if
   provided via `--weights <path>`).
2. If ComfyUI/torch gold output is available (`--gold <path>`), compares:
   - relL2 = ||out - gold|| / ||gold|| ≤ budget (default 3e-3 for most modules,
     1e-4 for elementwise/conditioning unit tests).
   - max abs diff ≤ budget.
3. Reports PASS/FAIL with the measured values; skips parity if `--gold` not given.

No private data: weights/gold paths are caller-supplied public paths only.

## 5. Logging & Timeouts

- Each module's build and test runs with a per-step timeout (default 300 s build,
  600 s test; configurable).
- stdout/stderr captured to `results/<module>/build.log` and `results/<module>/<test>.log`.
- On timeout, the process is terminated and status set to ERROR with detail
  "timeout".
- On non-zero exit, status FAIL with the tail of the log as detail.
- On skip, status SKIP with the reason.

## 6. Safety & Compliance

- No private paths/keys/personal data embedded; all paths configurable via flags
  or env vars (`XPU_HARNESS_WEIGHTS`, `XPU_HARNESS_GOLD`, `XPU_HARNESS_ROOT`).
- No edits to existing `xpu/` module dirs; this harness only reads them.
- Weights are never embedded; only paths are stored/compared.
- Single kernel work-item limit (≤ 98,304) is a module-level concern, declared in
  each module's BUILD.md and verified by the SYCL test on B70.

## 7. Deliverables

1. `DESIGN.md` (this file)
2. `README.md` (usage)
3. `config/modules.yaml` (per-module metadata)
4. `scripts/xpu-harness` (shell entry)
5. `scripts/build_module.sh`, `scripts/run_host_tests.sh`, `scripts/run_sycl_tests.sh`
6. `scripts/report.py` (result renderer)
7. `python/harness_core.py` (core orchestration)
8. `python/parity_check.py` (gold comparison)
9. `fixtures/synthetic_*.json` (tiny committed fixtures)
10. Test plan (section 8 below)

## 8. Test Plan

Host-only (runs now, no B70):
- xpu-conditioning: unit test (RNE ties-to-even, GEMM bit-exact, RMSNorm/RoPE/SwiGLU relL2).
- xpu-elementwise: unit test (same budgets).
- xpu-preprocess: unit test (resize/sample/tags/layout).
- xpu-missing-modules: unit test (tokenize/sample/mux synthetic).
- xpu-pipeline: orchestration flow (configure/prepare/run/release with stubs).
- xpu-pipeline-integration: orchestration + host module wiring.

B70 + oneAPI (declared, skipped off-B70):
- xpu-video-vae-encode, xpu-av-vd, xpu-qwen3vl-encoder: SYCL build + device smoke.
- xpu-bf16-attn, xpu-fusion, xpu-longctx: SYCL parity vs torch SDPA/gold.
- xpu-lora-upscale: SYCL build + Stage C slab plan smoke.
- xpu-addguide-multiref: packed layout parity vs ComfyUI gold.

Acceptance:
- All host tests PASS or SKIP (with reason); no unexpected crashes.
- Result table written; FAIL modules listed with log pointers.
- B70 device tests run on the target environment and reported back.