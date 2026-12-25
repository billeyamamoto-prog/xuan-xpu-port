# xpu-superbuild — unified superbuild / monorepo for all xpu-* modules

Integrates every standalone `xpu-*` module (VMM, stage runtime, TE, VAE,
conditioning, elementwise, attention, Spark, longctx, fusion, LoRA/upscale,
pipeline, validation harness, ComfyUI gold probe, ...) into a single CMake
superbuild — **without modifying any existing `xpu/` path**.

Each module stays in its own directory (`xpu-video-vae-encode`, `xpu-elementwise`,
etc.) and is added via `add_subdirectory()` (if it has its own CMakeLists.txt)
or via inline build rules (if not). Duplicate header names
(`sycl_compat.hpp`, `bf16_rne.hpp`, `xpu_common.hpp`, `sycl_kernels.hpp`) are
resolved by **target-scoped include paths** — each module's `include/` is added
only to its own targets, so there is no cross-module header collision.

## File layout

```
xpu-superbuild/
├── CMakeLists.txt          # top-level superbuild (add_subdirectory per module)
├── CMakePresets.json       # host / b70 CMake presets
├── build_all.sh            # one-key build entry point
├── test_all.sh             # one-key test entry point
├── BUILD.md                # build instructions
├── DESIGN.md               # design: duplicate headers, namespaces, integration
├── README.md               # this file
├── common/
│   └── sycl_compat.hpp     # canonical shared SYCL stub (one definition)
├── cmake/
│   └── module_config.cmake # per-module build config (std, build/test, needs)
├── modules/
│   └── module_index.md     # module index: source/item/purpose/API/B70/weights
├── patches/                # reserved for small per-module patches (unused)
└── scripts/                # reserved for helper scripts
```

## Prerequisites

Host build (no GPU, no DPC++):
- C++20 compiler (`g++`/`clang++`)
- CMake 3.24+
- Python 3.11+ (for Python modules)

B70 build (oneAPI DPC++ 2026.2 / oneDNN 2026.1 / SYCL):
- Intel oneAPI 2026.2 (`source /opt/intel/oneapi/setvars.sh`)
- `icpx` / `dpcpp` in PATH
- Arc Pro B70 device (for SYCL device tests; declared and skipped off-B70)

## Quick start

### Host (development / CI — no B70 needed)

```bash
cd /home/node/.orca/bots/bot-2/xpu-superbuild

# One-key build + test
./build_all.sh host
./test_all.sh host

# Or with CMake presets directly
cmake --preset host
cmake --build build/host -j $(nproc)
ctest --test-dir build/host --output-on-failure
```

### Build a subset of modules

```bash
./build_all.sh host xpu_elementwise,xpu_conditioning,xpu_vmm_staging_allocator
./test_all.sh host xpu_elementwise,xpu_conditioning
```

### B70 (oneAPI DPC++ 2026.2)

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
cd /home/node/.orca/bots/bot-2/xpu-superbuild

./build_all.sh b70
./test_all.sh b70

# Or with CMake presets
cmake --preset b70
cmake --build build/b70 -j $(nproc)
ctest --test-dir build/b70 --output-on-failure
```

SYCL device targets are built with `icpx -fsycl -O3`. On hosts without B70,
SYCL targets are declared but skipped at test time (never crash).

## Build variants (CMake presets)

| Preset | Compiler | SYCL | Tests | Use case |
|--------|----------|------|-------|----------|
| `host` | g++ | OFF | ON | Default dev/CI |
| `host-minimal` | g++ | OFF | OFF | Fast iteration |
| `b70` | icpx | ON | ON | B70 / oneAPI 2026.2 |

```bash
cmake --preset host-minimal   # fast, no tests
cmake --preset b70            # full SYCL on B70
```

## Python modules

Python-only modules (`xpu-validation-harness`, `xpu-comfyui-gold-probe`) have
no compile step. `test_all.sh host` parse-checks their Python files with
`ast.parse`. Run them directly on B70 with ComfyUI + public weights:

```bash
python3 xpu-validation-harness/python/harness_core.py --help
python3 xpu-comfyui-gold-probe/python/gold_probe.py --help
```

## Integrating with xpu-validation-harness

The superbuild complements (does not replace) `xpu-validation-harness`:
- Superbuild: one-key CMake build of all modules (host + B70).
- Harness: per-module build/test/parity matrix with graceful skip logic.

```bash
cd /home/node/.orca/bots/bot-2/xpu-validation-harness
python3 python/harness_core.py \
    --root /home/node/.orca/bots/bot-2 \
    --modules xpu-elementwise,xpu-conditioning,xpu-vmm-staging-allocator \
    --build host --test host
```

## Duplicate headers & namespaces (resolved)

See `modules/module_index.md` §"Duplicate / conflicting headers". Summary:
- `sycl_compat.hpp` × 9 modules → target-scoped include paths; canonical copy in `common/`.
- `bf16_rne.hpp` × 5, `xpu_common.hpp` × 3, `sycl_kernels.hpp` × 3 → target-scoped.
- Namespaces: every module uses its own `xpu_<name>` namespace; only `sycl` is
  shared (forward-declarations + inline functions, ODR-safe).

## Compile status (honest)

No DPC++ compiler / Arc B70 in this environment. Host C++20 path compiles
standalone via `common/sycl_compat.hpp` stubs. SYCL path maps to oneAPI DPC++
on B70. **Not compiled here.** Verify on B70 with oneAPI 2026.2.

## Attribution

Original code, Apache-2.0, derivative of xuan's standalone modules
(https://github.com/yixuzang01-design/xuan). Public information only; no
ComfyUI code copied; no private files/keys/personal data.
