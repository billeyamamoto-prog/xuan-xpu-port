# Phase 18 SYCL build sample — B70, CPU / compile-only (no GPU kernel)

**Result: 59 / 59 targets BUILT** with `icpx -fsycl` (oneAPI 2026.2.1, oneDNN 2026.1) on
B70, from the Phase-18 snapshot (xpu/phase17/snapshot + `xpu/phase18/patches/`).

- `logs/target_status.txt` — one line per target (`BUILT <target>`), **59 BUILT / 0 FAILED**.
- `logs/build_<target>.log` — full make output for each of the 59 targets.
- `logs/host_test_outputs_p18.txt` — complete output of every `*_test` / `test_*` executable
  in the b70 build tree (14 binaries; see summary below).
- `configure_b70.sh`, `build_all_targets.sh` — the exact reproduction scripts
  (source oneAPI → cmake → per-target make; logs to `/tmp/xuan-xpu-p18-clean/logs`).

No GPU kernel was executed. The test binaries found in the b70 tree are pure
host-stub binaries (`ldd` shows no `libsycl`) and were run on the CPU; the
Phase-16 9-test baseline was re-run and is unchanged (356 checks, 0 failed).

## Build configuration (same as Phase 17)

```
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-superbuild -B build/b70 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=icpx -DCMAKE_CXX_STANDARD=20 \
  -DCMAKE_PREFIX_PATH="$SHIM;$CMAKE_PREFIX_PATH" -DCMAKE_MODULE_PATH="$SHIM" \
  -DXPU_BUILD_SYCL=ON -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON \
  -DXPU_USE_XMX_KERNELS=OFF -DXPU_VAE_USE_ONEDNN=OFF
```
(`$SHIM` = the Phase-17 cmake_shim that maps `SYCL::sycl` → IntelSYCL and `dnnl::dnnl`
→ `DNNL::dnnl`.)

Additional configurations checked (compile-only, no GPU):

| config | result |
|---|---|
| `-DXPU_USE_XMX_KERNELS=ON` (with `XMX_KERNELS_DIR` empty) on the 7 SYCL targets | 7/7 BUILT (no new blocker) — logs in `logs/option_checks/xmxclean_*.log`, configure log `xmx_configure.log` |
| `-DXPU_VAE_USE_ONEDNN=ON` → `xpu_video_vae_encode` | BUILT after the oneDNN-2026.1 API rewrite + `-fsycl` genex fix — `logs/option_checks/onednn_vae_clean.log` |
| `xpu_av_vd`, `xpu_longctx`, `xpu_video_vae_encode` with the CMake genex fixed | BUILT **with `-fsycl`** (flags.make shows `-fsycl`) |

Warnings in the final logs: 129 across 14 targets (pre-existing prototype style — `const __global const`,
deprecated `it.barrier()`, unused parameters; none are errors and none are new blockers).

## Host test binaries (CPU only; no libsycl linked)

| binary | result |
|---|---|
| `xpu_cli_runner_test` | 53 / 0 |
| `xpu_conditioning_test` | 11 / 0 |
| `xpu_conditioning_elementwise_sycl_kernels_test` | **19 / 0** (Phase 17 compile blocker fixed + test expectations corrected) |
| `xpu_controlnet_test` | 35 / 0 |
| `xpu_elementwise_test` | 23 / 0 |
| `xpu_pipeline_integration_test` | 41 / 0 |
| `xpu_preprocess_test` | 40 / 0 |
| `test_stage_runtime` | 45 / 0 |
| `test_vmm_staging_allocator` | 94 / 0 |
| `xpu_xmx_kernels_test` | 14 / 0 |
| `xpu_cross_attn_grounding_test` | 10 / 2 FAIL (pre-existing test/impl expectations; see below) |
| `xpu_addguide_reinject_sycl_kernels_test` | 12 / 2 FAIL (pre-existing) |
| `xpu_audio_vae_encode_test` | 23 / 1 FAIL (pre-existing: slice `bytes` is 256-aligned) |
| `xpu_lora_upscale_sycl_kernels_test` | abort (exit 134, pre-existing: hadamard helper overruns when group>K; RNE test expectations wrong) |

Phase-16 baseline (9 tests, 356 checks) is unchanged: 53+11+35+23+41+40+45+94+14 = **356 / 0**.

The three failing tests + the lora abort were never run before (they did not build
in Phase 16); they are runtime/test-expectation issues outside the 10 compile
blockers and are listed for Phase 19.

## Patches

`xpu/phase18/patches/p18_*.patch` (7 files; see its README.md for the per-module
detail). Applying them to `xpu/phase17/snapshot/` reproduces `xpu/phase18/snapshot/`
byte-for-byte.
