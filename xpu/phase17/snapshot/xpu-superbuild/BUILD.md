# Build — xpu-superbuild

Unified CMake superbuild for all `xpu-*` modules. Two environments:
`host` (g++/clang++ C++20, no GPU, no DPC++) and `b70` (icpx -fsycl,
oneAPI 2026.2 / oneDNN 2026.1, Arc Pro B70).

## 1. One-key build (recommended)

```bash
cd /home/node/.orca/bots/bot-2/xpu-superbuild

# Host (default)
./build_all.sh host                 # build everything
./build_all.sh host --clean         # clean rebuild
./build_all.sh host xpu_elementwise,xpu_conditioning   # subset

# B70 (oneAPI 2026.2)
source /opt/intel/oneapi/setvars.sh
./build_all.sh b70

# Tests
./test_all.sh host
./test_all.sh b70
```

## 2. CMake presets (manual)

```bash
# Host
cmake --preset host
cmake --build build/host -j $(nproc)
ctest --test-dir build/host --output-on-failure

# B70
source /opt/intel/oneapi/setvars.sh
cmake --preset b70
cmake --build build/b70 -j $(nproc)
ctest --test-dir build/b70 --output-on-failure
```

## 3. Compile options

| Variant | C++ standard | Compiler flags | SYCL |
|---------|-------------|----------------|------|
| Host | 20 | `-Wall -Wextra -O2 -std=c++20` | no |
| B70 | 20 | `-fsycl -O3 -std=c++20` | yes (`icpx`) |

Modules that declare C++17 (`xpu-fusion`, `xpu-longctx`, `xpu-pipeline`,
`xpu-av-vd`, `xpu-video-vae-encode`) keep their own standard within their
subdirectory; the superbuild defaults to C++20 but each target's standard is
respected.

## 4. oneDNN 2026.1 (B70 only)

Modules using oneDNN (`xpu-xmx-kernels`, `xpu-conditioning-elementwise-sycl-kernels`)
link oneDNN convolution/matmul primitives on B70. Ensure oneDNN 2026.1 is
available via oneAPI 2026.2 setvars. Host builds use reference stubs (no
oneDNN needed).

## 5. Python modules (no compile)

`xpu-validation-harness` and `xpu-comfyui-gold-probe` are Python-only:
- `build_all.sh` / `test_all.sh` parse-check their `.py` files with `ast.parse`.
- Run directly: `python3 xpu-validation-harness/python/harness_core.py --help`

## 6. Integrating into xpu-validation-harness

The superbuild does not replace the harness. Run the harness against the bot
root to get the per-module build/test/parity matrix:

```bash
cd /home/node/.orca/bots/bot-2/xpu-validation-harness
python3 python/harness_core.py \
    --root /home/node/.orca/bots/bot-2 \
    --build host --test host
```

Modules with `needs_b70`, `needs_weights`, or `needs_gold` are skipped
gracefully off-B70 (never crash).

## 7. Compile status (honest)

No DPC++ compiler / Arc B70 in this environment. Host C++20 path compiles
standalone via `common/sycl_compat.hpp` stubs. SYCL path **not compiled here**;
verify on B70 with `icpx -fsycl -O3 -std=c++20` and oneAPI 2026.2.

## 8. Attribution

Original code, Apache-2.0, derivative of xuan's standalone modules. Public
information only; no existing `xpu/` path modified; no private data.
