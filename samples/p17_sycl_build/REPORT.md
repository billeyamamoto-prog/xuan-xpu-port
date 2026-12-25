# Phase 17 — B70 SYCL (icpx -fsycl) build: REPORT

B70, oneAPI 2026.2.1 (`icpx` 2026.2.1, `-fsycl`), oneDNN 2026.1, cmake 3.28.3.
No GPU kernel was executed in this phase (compile + link only; see `XPU_PORT_PHASE17.md` §5).

## Build

- Snapshot: B70 `/tmp/xuan-xpu-p17` = Phase-16 snapshot + Phase-17 patches
  (`xpu/phase17/patches/p17_*.patch`, applied to `xpu/phase16/snapshot/`).
- Configure (the `b70` preset equivalent; the preset itself does not pass the
  IntelSYCL/dnnl shim, see below):

```bash
source /opt/intel/oneapi/setvars.sh
bash .../samples/p17_sycl_build/configure_b70.sh
# == cmake -S xpu-superbuild -B xpu-superbuild/build/b70 -DCMAKE_BUILD_TYPE=Release \
#      -DCMAKE_CXX_COMPILER=icpx -DCMAKE_CXX_STANDARD=20 \
#      -DCMAKE_PREFIX_PATH="/tmp/xuan-xpu-p17/cmake_shim;$CMAKE_PREFIX_PATH" \
#      -DCMAKE_MODULE_PATH=/tmp/xuan-xpu-p17/cmake_shim \
#      -DXPU_BUILD_SYCL=ON -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON \
#      -DXPU_USE_XMX_KERNELS=OFF -DXPU_VAE_USE_ONEDNN=OFF
bash .../samples/p17_sycl_build/build_all_targets.sh   # per-target make, logs in logs/
```

The CMake shim `/tmp/xuan-xpu-p17/cmake_shim` (created by `configure_b70.sh`)
provides the two names oneAPI does not ship: `FindSYCL.cmake` mapping the
generic `SYCL::sycl` package onto `IntelSYCL::SYCL_CXX`, and a `dnnl-config.cmake`
alias `dnnl::dnnl` → `DNNL::dnnl` (oneDNN 2026.1 installs `DNNL::dnnl`).

## Results

**49 BUILT / 10 FAILED** (59 targets; `logs/target_status.txt`, table in
`logs/target_status.md`, first errors in `logs/failures_summary.txt`,
per-target full logs in `logs/build_<target>.log`).

All 18 Phase-16 FAILED targets (SYCL/kernel targets): **11 BUILT, 7 FAILED**.

BUILT (newly):
`xpu_fusion`, `xpu_audio_vae_encode_host`, `xpu_audio_vae_encode_sycl`,
`xpu_conditioning_sycl`, `xpu_controlnet_sycl`, `xpu_addguide_multiref_sycl`,
`xpu_addguide_reinject_sycl_kernels_host`, `xpu_addguide_reinject_sycl_kernels_sycl`,
`xpu_lora_upscale_sycl_kernels_host`, `xpu_lora_upscale_sycl_kernels_sycl`,
`xpu_lora_upscale_sycl_kernels_test`, `xpu_conditioning_elementwise_sycl_kernels_host`,
`xpu_conditioning_elementwise_sycl_kernels_sycl`, `xpu_cross_attn_grounding_host`,
`xpu_cross_attn_grounding_sycl`, `xpu_addguide_multiref_host`, `xpu_xmx_kernels_sycl`,
`xpu_conditioning_elementwise_sycl_kernels_host`, and the previously-failed
host CLI/runner targets (`convert_weights`, `muxer`, `sample_schedule`, `tokenize`,
`xpu_missing_modules_host`, `xpu_cli_runner*`, `xpu_pipeline_integration_host`, …).

FAILED (10): `xpu_av_vd`, `xpu_video_vae_encode`, `xpu_longctx`,
`xpu_qwen3vl_encoder_host`, `xpu_qwen3vl_encoder_sycl`, `xpu_bf16_attn_host`,
`xpu_bf16_attn_sycl`, `xpu_sparse_attn_host`, `xpu_sparse_attn_sycl`,
`xpu_conditioning_elementwise_sycl_kernels_test`.

### Root causes fixed (summary; see `xpu/phase17/patches/README.md`)

1. **The real oneAPI `<sycl/sycl.hpp>` was shadowed** by the superbuild's own
   host stub (`common/sycl/sycl.hpp`, on the global `-I common`), so even
   `icpx -fsycl` compiled against the stub. The stub now defers to the real
   header using `__has_include_next(<sycl/ext/oneapi/bfloat16.hpp>)` as the
   "real oneAPI installed" probe.
2. **The host-stub SYCL API was too small** (only queue/malloc/wait) — the
   kernel sources use `submit`, `parallel_for`, `handler`, `range`, `id`,
   `nd_item`, `nd_range`, `event`, `local_accessor`, `no_init`, `sub_group`,
   `reduce_over_group`, `plus`/`maximum`/`logical_and`, `reqd_sub_group_size`,
   `barrier`, `__sycl_inline__`. The stub now models all of these (serial host
   execution semantics).
3. **bf16 storage type**: the prototype's `__hip_bfloat16` (.bits, 16-bit raw)
   is not a HIP/SYCL type; the module bf16 headers now define one portable
   struct (with `explicit operator float` / `explicit ctor(float)`) and guarded
   `bf16_raw_bits`/`bf16_from_raw` (duplicate definitions across modules caused
   redefinitions when two bf16 headers are in one TU).
4. **Real source bugs in the prototype kernel/driver code**, exposed by the
   icpx compile: parameter-name collisions (`queue& q` + a buffer named `q`),
   `std::<f>f` float-math calls (icpx `std::` has only `float`/`double`
   overloads), missing includes, `return fail(...)` in `void` functions,
   `pstr(s, i+1, …)` rvalues, `SafetensorsView` missing default ctor, missing
   struct fields (`dilation`, `rms_norm_eps`, `te_output_mode`, schema fields),
   `for_each_1d` declared-only in Fusion (moved inline to the header),
   `leaf __builtin_amdgcn_rcpf` (AMD-only), `MlpFusionConfig` duplicate
   structs, `local_accessor{range, no_init}` (needs a `handler&` in SYCL 2020 →
   restructured `q.submit(... cgh.parallel_for(...))` for bf16-attn,
   sparse-attn, longctx), `JValue` recursive `std::vector<std::pair<std::string,
   JValue>>` (libstdc++ static_assert → `unique_ptr` indirection), C++17 vs
   `std::bit_cast` (bumped those modules to C++20), `video-vae-encode`
   `target_compile_options()` before `add_library()` (configure abort),
   `HostTensor` never defined, `EncoderSchema` missing fields.
5. **CMake**: C++ standard 17→20 for 4 modules; `XPU_VAE_USE_ONEDNN` no longer
   forced ON when the user says OFF.

### Remaining FAILED (10 SYCL + 3 tests) — specific blockers

- `xpu_av_vd`: `av_vd_xpu.cpp:1121` passes `bw.norm1_w.weight` (`const float*`
  schema-driven weights) to `launch_rmsnorm_qk_rope` whose `norm_w` is
  `const __hip_bfloat16*` — **the driver's f32-centric weight structs and the
  bf16 kernel signatures disagree**; needs a design pass (which type the decoder
  weights are, and whether the kernel must convert f32→bf16).
- `xpu_video_vae_encode`: `video_vae_encode_xpu.cpp:296` — `static_cast<const
  char*>(const float*)` and `sycl::event` used in a boolean context — the
  driver after `stage()` expects a different type. (Plus schema shape fields
  more.)
- `xpu_qwen3vl_encoder_*`: `qwen3vl_encoder_xpu.cpp:483` passes a
  `__hip_bfloat16*` to a `float*` kernel parameter (same f32 vs bf16 mismatch).
- `xpu_bf16_attn_*`: `xpu_bf16_attn.cpp:274` — a second kernel (float* `out`
  variant) casts `out` to `__hip_bfloat16*`; and `handler&` cannot be a kernel
  parameter (needs the kernel signature to avoid capturing the handler; e.g.
  pass the local accessor in, or restructure).
- `xpu_sparse_attn_*`: `attn_sparse_xpu.cpp:309` — another ill-formed
  `bit_cast` (and `v_scale` undeclared at 340).
- `xpu_longctx`: `kMaxWorkgroups`/`kThreadsPerWG` constants were never defined
  in the .cpp (only `kThreads` etc. local).
- Tests: `xpu_cross_attn_grounding_test` (uses `sycl::queue{}` temporaries),
  `xpu_addguide_reinject_sycl_kernels_test` (passes `nullptr` for a
  `const ReinjectState&`), `xpu_audio_vae_encode_test` (link error),
  `xpu_conditioning_elementwise_sycl_kernels_test` (more bf16/float test-vector
  type mismatches).

## Notes

- No GPU kernel was run. `xpu-smi`, `dmesg` and owner containers were not touched.
- B70 `/tmp/xuan-xpu-p17` remains on B70 for verification (can be deleted).
- g++ host build (Phase 16) was not rebuilt here; the Phase-16 `build/host`
  remains in `/tmp/xuan-xpu-p16` (untouched).
