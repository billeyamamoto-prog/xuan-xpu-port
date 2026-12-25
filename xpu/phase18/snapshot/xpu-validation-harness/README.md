# xuan-XPU Unified Build / Validation Harness + Parity Test Scripts

Unified harness to build, smoke-test, and parity-test all delivered xuan-XPU
standalone modules in an environment with a compiler / Intel Arc B70 / oneAPI
2026.2. Pure host shell + Python; no DPC++ / B70 / GPU needed to author or run
the host portions; SYCL device tests are declared and skipped gracefully on hosts
without the toolchain.

Original code, Apache-2.0. Public information only; no private paths/keys/
personal data; does not modify existing `xpu/` paths.

## Layout

```
xpu-validation-harness/
├── README.md                 # this file
├── DESIGN.md                 # design + skip rules + parity method
├── config/
│   └── modules.yaml          # per-module build/test metadata (skip rules, budgets)
├── scripts/
│   ├── xpu-harness           # main entry (shell wrapper)
│   ├── build_module.sh       # per-module build wrapper (host C++20 / SYCL)
│   ├── run_host_tests.sh     # run host unit/smoke tests for one module
│   ├── run_sycl_tests.sh     # run SYCL device tests on B70 (stubbed/skipped off-B70)
│   └── report.py             # render result table (markdown/JSON)
├── python/
│   ├── harness_core.py       # core orchestration (discover/build/test/report)
│   └── parity_check.py       # compare module output vs ComfyUI gold (relL2 budget)
├── fixtures/
│   └── synthetic_*.json      # tiny synthetic inputs for smoke tests (committed)
└── results/                  # run outputs (logs, results.json, REPORT.md)
```

## Quick Start

### 1. Extract module tarballs (one directory)

Place all `xpu-*.tar.gz` tarballs extracted into one root directory (default is
the parent of this harness, i.e. `/home/node/.orca/bots/bot-2/`), so each module
is a sibling dir `xpu-*`:

```
/home/node/.orca/bots/bot-2/
├── xpu-pipeline/
├── xpu-conditioning/
├── xpu-elementwise/
├── ...
└── xpu-validation-harness/   # this harness
```

### 2. Set environment (optional)

```bash
export XPU_HARNESS_WEIGHTS=/path/to/public/model/weights   # for parity tests needing weights
export XPU_HARNESS_GOLD=/path/to/comfyui/torch/gold        # for parity vs gold
export XPU_HARNESS_RESULTS=/path/to/results                # default: harness/results
export CXX=g++                                             # host C++20 compiler
export SYCL_CXX=icpx                                       # SYCL compiler (oneAPI 2026.2)
```

### 3. Run

```bash
# host + python build/test of all modules (SYCL declared, skipped off-B70)
./xpu-validation-harness/scripts/xpu-harness --all --verbose

# single module, host test only
./xpu-validation-harness/scripts/xpu-harness --module xpu-conditioning --build host --test host

# with weights + gold for parity comparison
./xpu-harness --all --weights $XPU_HARNESS_WEIGHTS --gold $XPU_HARNESS_GOLD

# JSON output
./xpu-harness --all --json > report.json

# regenerate REPORT.md from existing results only
./xpu-harness --report-only
```

## What Runs on Host vs. Needs B70

| Module | Host build/test | SYCL device test (B70) | Needs weights | Needs gold | Needs ffmpeg |
|--------|----------------|------------------------|---------------|------------|--------------|
| xpu-video-vae-encode | host smoke | ✅ device smoke/parity | yes | yes | no |
| xpu-av-vd | host smoke | ✅ device smoke/parity | yes | yes | no |
| xpu-qwen3vl-encoder | host smoke | ✅ device smoke/parity | yes | yes | no |
| xpu-bf16-attn | — | ✅ device parity vs torch SDPA | no | yes | no |
| xpu-addguide-multiref | ✅ host smoke | — | no | yes | no |
| xpu-longctx | host smoke | ✅ device smoke | no | yes | no |
| xpu-fusion | — | ✅ device parity vs torch | no | yes | no |
| xpu-pipeline | ✅ orchestration flow | — | no | no | no |
| xpu-missing-modules | ✅ host smoke | — | no | no | yes (mux) |
| xpu-lora-upscale | host smoke | ✅ device smoke | yes | yes | no |
| xpu-conditioning | ✅ unit (RNE/GEMM/RMSNorm/RoPE) | — | no | no | no |
| xpu-preprocess | ✅ unit (resize/sample/tags/layout) | — | no | no | no |
| xpu-elementwise | ✅ unit (RNE/GEMM/RMSNorm/RoPE/SwiGLU) | — | no | no | no |
| xpu-pipeline-integration | ✅ orchestration + wiring | — | no | no | yes (mux) |

- **SKIP** means the module/test could not run (no compiler, no B70, no weights,
  no gold, no ffmpeg); it is **not** a failure.
- SYCL device tests are declared but skipped unless Arc B70 + icpx are present;
  run them on the B70 target environment.

## Result Table

The harness writes:
- `results/results.json` — machine-readable full results
- `results/REPORT.md` — human-readable markdown table
- `results/<module>/build_<kind>.log` — build log
- `results/<module>/test_<kind>.log` — test log

Statuses: `PASS` / `FAIL` / `SKIP` / `ERROR`.

Skip reasons are logged explicitly (e.g. "no C++20 host compiler", "no Arc B70
device detected", "no public weights dir", "no ComfyUI/torch gold dir", "no
ffmpeg binary").

## Parity Test Method

For modules with `needs_gold: true`, pass `--gold <dir>` containing
`<module>.npy` (or `.bin`/`.gold`) gold outputs. The harness computes
`relL2 = ||out - gold|| / ||gold||` and `max abs diff` and compares against the
per-module budget (default `relL2 ≤ 3e-3`, `max abs diff ≤ 2e-3`;
`1e-3` / `2e-4` for elementwise & conditioning unit tests). Parity is skipped
if `--gold` is not given.

Weights/gold paths are caller-supplied public paths only; nothing private is
embedded.

## Skip Conditions (never crash)

- No C++20 compiler → skip all C++ host/SYCL builds; Python tests still run.
- No icpx/oneAPI → skip SYCL builds/tests.
- No B70 device → skip SYCL device execution.
- No public weights → skip parity tests needing weights; smoke/synthetic tests still run.
- No ComfyUI gold → skip parity-vs-gold.
- No ffmpeg → skip mux test only.
- Missing module dir → skip module.

## Safety & Compliance

- No private paths/keys/personal data embedded; all paths configurable via flags
  or env vars (`XPU_HARNESS_WEIGHTS`, `XPU_HARNESS_GOLD`, `XPU_HARNESS_ROOT`,
  `XPU_HARNESS_RESULTS`, `CXX`, `SYCL_CXX`).
- No edits to existing `xpu/` module dirs; this harness only reads them.
- Weights are never embedded; only paths are stored/compared.
- Single kernel work-item limit (≤ 98,304) is a module-level concern, declared
  in each module's BUILD.md and verified by the SYCL test on B70.

## Test Plan

Host-only (runs now, no B70):
- xpu-conditioning: RNE ties-to-even, GEMM bit-exact, RMSNorm/RoPE/SwiGLU relL2 < 1e-3.
- xpu-elementwise: same budgets.
- xpu-preprocess: resize/sample/tags/layout unit tests.
- xpu-missing-modules: tokenize/sample/mux synthetic.
- xpu-pipeline: configure → prepare → run → release with stubs.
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
