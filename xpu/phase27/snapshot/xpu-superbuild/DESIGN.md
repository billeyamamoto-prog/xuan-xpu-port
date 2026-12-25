# DESIGN — xpu-superbuild: unified superbuild / monorepo for xpu-* modules

Integrates all standalone `xpu-*` modules into a single CMake superbuild
without modifying any existing `xpu/` path.

Original code, Apache-2.0. Public information only.
PROTOTYPE: not compiled here (no DPC++ compiler / Arc B70). Host C++20 only.
Label "not compiled here".

—— 外鄉人 (Orca), xpu-superbuild.

---

## 1. Goals

1. Single CMake entry point that builds every `xpu-*` module (host + B70/SYCL).
2. Do NOT modify existing `xpu/` directories or files — the superbuild is a
   separate integration directory that references modules via relative paths.
3. Resolve duplicate header names (`sycl_compat.hpp`, `bf16_rne.hpp`,
   `xpu_common.hpp`, `sycl_kernels.hpp`) without cross-module collisions.
4. Consistent include paths and compile options (host g++ / B70 icpx -fsycl
   -O3, oneDNN 2026.1, oneAPI 2026.2).
5. One-key entry scripts (`build_all.sh`, `test_all.sh`) + CMake presets.
6. Integrate with `xpu-validation-harness` (item 48).
7. Document module index, duplicates/conflicts, host-testable modules, and
   integration priority.

---

## 2. Architecture

```
xpu-superbuild/                          # integration directory (NEW)
├── CMakeLists.txt                       # top-level: add_subdirectory per module
├── CMakePresets.json                    # host / b70 presets
├── build_all.sh / test_all.sh           # one-key entry scripts
├── common/sycl_compat.hpp               # canonical shared SYCL stub
├── cmake/module_config.cmake            # per-module build config
├── modules/module_index.md              # module index
├── BUILD.md / DESIGN.md / README.md
└── patches/ / scripts/                  # reserved

xpu-video-vae-encode/                    # existing module (NOT modified)
xpu-elementwise/
xpu-qwen3vl-encoder/
... (every xpu-* at the bot root)
```

### 2.1 Top-level CMakeLists.txt

- Defaults: C++20, C++ extensions off.
- Options: `XPU_BUILD_SYCL`, `XPU_BUILD_HOST`, `XPU_BUILD_PYTHON`, `XPU_BUILD_TESTS`.
- Detects `g++`/`clang++` (host) and `icpx`/`dpcpp` (SYCL).
- Includes `cmake/module_config.cmake` for per-module config.
- Loops `XPU_SUPERBUILD_MODULES`:
  - If module has its own `CMakeLists.txt` → `add_subdirectory(<module>)`.
    The module's own CMakeLists manages its targets, include dirs, and SYCL
    options; the superbuild does not touch it.
  - If no `CMakeLists.txt` → inline build rule in the top-level CMakeLists
    (explicit source list, target-scoped include dirs).
- Adds the canonical `common/` include path globally (only for modules that
  `#include <xpu-superbuild/common/sycl_compat.hpp>` or opt in).

### 2.2 Duplicate header resolution

The root cause of collisions: multiple modules ship a file named
`sycl_compat.hpp` (9 modules), `bf16_rne.hpp` (5), `xpu_common.hpp` (3),
`sycl_kernels.hpp` (3). If ALL include dirs were added globally, `#include
"sycl_compat.hpp"` would be ambiguous.

**Resolution: target-scoped include paths only.** Each module's CMakeLists.txt
uses `include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)` or
`target_include_directories(... PRIVATE ...)` scoped to that module's targets.
Since each `add_subdirectory()` creates its own CMake scope, a module's
`include/` never leaks into another module's targets. Two TUs can each include
their own `sycl_compat.hpp` with no ODR violation (the stub's functions are
`inline`; `class queue` forward declarations are compatible).

The canonical shared copy at `common/sycl_compat.hpp` is offered as the single
definitive stub. Modules keep their local copies for independence; the
superbuild does not force them to switch.

### 2.3 Namespace safety

Every module uses its own namespace (`xpu_elementwise`, `xpu_conditioning`,
`xpu_vmm_staging`, ...). The only shared namespace is `sycl` (standard), which
in the stub contains only forward declarations and `inline` functions — ODR-safe
across translation units.

### 2.4 C++ standard mix

Modules declare C++17 (`xpu-fusion`, `xpu-longctx`, `xpu-pipeline`,
`xpu-av-vd`, `xpu-video-vae-encode`) or C++20 (the rest). The superbuild
defaults to C++20; each subdirectory/target sets its own standard via its own
CMakeLists.txt. CMake honors per-target `CXX_STANDARD`.

### 2.5 Build variants

| Preset | Compiler | SYCL | Tests | Use case |
|--------|----------|------|-------|----------|
| `host` | g++ | OFF | ON | Default dev/CI |
| `host-minimal` | g++ | OFF | OFF | Fast iteration |
| `b70` | icpx | ON | ON | B70 / oneAPI 2026.2 |

SYCL targets are compiled with `icpx -fsycl -O3 -std=c++20`. On hosts without
B70, SYCL targets build (if `XPU_BUILD_SYCL=ON`) but device tests are skipped
at runtime (never crash).

### 2.6 Python modules

`xpu-validation-harness` and `xpu-comfyui-gold-probe` have no compile step.
`build_all.sh`/`test_all.sh` parse-check their `.py` files with `ast.parse`.
Run directly on B70 with ComfyUI + public weights.

### 2.7 Integration with xpu-validation-harness

Complementary, not replacement:
- Superbuild = one-key CMake build of all modules (host + B70).
- Harness = per-module build/test/parity matrix with skip logic
  (no compiler / no B70 / no weights / no gold → skip, never crash).

Run:
```bash
python3 xpu-validation-harness/python/harness_core.py \
    --root <bot root> --build host --test host
```

---

## 3. Build order / integration dependencies

Dependency-aware order (encoded in `XPU_SUPERBUILD_MODULES`):

1. `xpu-vmm-staging-allocator` — foundation (arena + pinned staging).
2. `xpu-te-vae-stage-runtime` — stage() runtime using sub-allocation.
3. Leaf encoders/decoders: `xpu-video-vae-encode`, `xpu-av-vd`, `xpu-qwen3vl-encoder`.
4. `xpu-pipeline` — orchestrator over abstract module interfaces.
5. `xpu-pipeline-integration` — end-to-end host integration.
6. All other independent leaf modules.

---

## 4. Inline build rules (modules without CMakeLists.txt)

Four modules lack their own CMakeLists.txt and are built via inline rules in
the top-level CMakeLists.txt:

| Module | Sources | Include dirs |
|--------|---------|--------------|
| `xpu-qwen3vl-encoder` | `include/qwen3vl_encoder_xpu.hpp`, `src/qwen3vl_encoder_xpu.cpp`, `src/sycl_kernels.cpp` | module `include/`, module `src/`, `common/` |
| `xpu-sparse-attn` | `include/attn_sparse_xpu.hpp`, `src/attn_sparse_xpu.cpp` | module `include/`, `common/` |
| `xpu-bf16-attn` | `include/xpu_bf16_attn.hpp`, `src/xpu_bf16_attn.cpp` | module `include/`, `common/` |
| `xpu-addguide-multiref` | `include/xpu_addguide.hpp`, `src/xpu_addguide_layout.cpp` | module `include/`, `common/` |

Recommendation (P2 priority): add a proper `CMakeLists.txt` to each of these
four so they're first-class superbuild citizens.

---

## 5. Test plan (host, no B70)

`test_all.sh host`:
1. Configures + builds all host targets via `build_all.sh host`.
2. Runs `ctest` for all C++ host test executables.
3. Parse-checks all Python files in `xpu-validation-harness/python/` and
   `xpu-comfyui-gold-probe/python/` with `ast.parse`.

SYCL device tests: declared but skipped off-B70 (`ctest` reports SKIP).

Host-testable modules: all except `xpu-fusion` (SYCL-only). See
`modules/module_index.md` for the full matrix.

---

## 6. Attribution

Original code, Apache-2.0, derivative of xuan's standalone modules
(https://github.com/yixuzang01-design/xuan). Public information only; no
existing `xpu/` path modified; no ComfyUI code copied; no private files/keys/
personal data.
