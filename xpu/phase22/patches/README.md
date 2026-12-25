# Phase 22 patches (compile/link + host-test fixes for the NIMNIM delivery)

`xpu/phase22/snapshot/` = `xpu/phase21/snapshot/` with **both NIMNIM-delivered
modules overwritten** (`xpu-sparse-attn/` = NIMNIM delivery, `xpu-vae-perf-opt/`
= NIMNIM delivery, new) plus the fixes below.  `OLD-xpu-sparse-attn-p21/` is
kept in the snapshot as the phase-21 baseline for comparison only (not built).

Baselines used by each patch:

- `xpu-sparse-attn/*` and `xpu-vae-perf-opt/*`: the NIMNIM delivery
  (`/home/node/.orca/bots/nimnim/{xpu-sparse-attn,xpu-vae-perf-opt}`;
  tarballs `xpu-sparse-attn-impl.tar.gz` sha256 `8f54f485…`, `xpu-vae-perf-opt-impl.tar.gz`
  sha256 `2eca072a…`; the tarballs are byte-identical to the directories).
- `xpu-superbuild/*`: the phase-21 snapshot (`xpu/phase21/snapshot/xpu-superbuild`).

Every patch is a git-format unified diff; `git apply -p1` from a copy of the
corresponding baseline reproduces `xpu/phase22/snapshot/` **byte-for-byte**
(verified for all 10 patches).

| patch | contents |
|---|---|
| `p22_xpu-sparse-attn_src_attn_sparse_xpu.cpp.patch` | **Compile fixes for the first B70 build (oneAPI 2026.2.1 / DPC++ 2026.2)**: ① the pre-unified `joint_matrix` API (`jm::fill/load/store/mul_add`, `joint_matrix(sg)` ctor, `sg.get_group_id().get_linear_id()`) does not exist in 2026.2 — replaced by the unified API (`joint_matrix_fill`, `joint_matrix_load/store` with `multi_ptr` + layout-templated tile types, `joint_matrix_mad`), `sg.get_group_linear_id()/get_group_linear_range()`; ② removed the second `__hip_bfloat16` struct definition (redefinition vs the header); ③ the fused kernel no longer constructs `local_accessor{range, no_init}` inside the kernel body (no such ctor) — the three local_accessors are built by the command-group handler in `launch_attn_sparse_xpu` and passed as kernel args; ④ `it.barrier()` → `sycl::group_barrier(it.get_group())` (non-deprecated spelling); ⑤ `__hip_bfloat16(0)` → `__hip_bfloat16(static_cast<uint16_t>(0))` (host-stub ctor ambiguity). |
| `p22_xpu-sparse-attn_include_attn_sparse_xpu.hpp.patch` | **Implementation fixes found by the host tests**: ① `ordered_fp16_decode` was not the inverse of `ordered_fp16_encode` (branches swapped) → `decode(encode(0.0f))` returned 0x7fff NaN and `select_topk_blocks` ranked proxy scores wrongly; ② `select_topk_blocks` could overwrite forced (sink/diagonal) entries when the forced blocks already fill the top-k budget (case B in `test_sparse_attn`). |
| `p22_xpu-sparse-attn_tests_test_sparse_attn.cpp.patch` | **Test fixes**: ① monotonicity check compared the ratio in the wrong direction; ② bf16 round-trip sweep now skips NaN payload patterns (the RNE helper intentionally quiets NaNs — 0x7FB1 → 0x7FF1); ③ the f64 attention reference now includes the synthetic tail state the pipeline compares against (was 0.11 relL2, now ~2e-3 = bf16 rounding level). |
| `p22_xpu-vae-perf-opt_src_vae_perf_opt.cpp.patch` | **Compile fix**: `dnnl::sycl_interop::make_engine(q)` does not exist in oneDNN 2026.1 — it takes `(device, context)`; call `make_engine(q.get_device(), q.get_context())` (NOTES-IMPL §6 verify-point 1). |
| `p22_xpu-vae-perf-opt_include_vae_perf_opt.hpp.patch` | **Compile fixes**: ① `__hip_bfloat16` was excluded under `__SYCL_DEVICE_ONLY__` ("HIP headers provide it") but oneAPI 2026.2 has no such type → device pass failed with "unknown type name `__hip_bfloat16`"; guard now mirrors xpu-sparse-attn (defined on device passes too); ② `f32_to_bf16_rne` / `bf16_to_f32` moved from the .cpp anonymous namespace to inline header helpers so the host test can call them (it includes the header only). |
| `p22_xpu-vae-perf-opt_CMakeLists.txt.patch` | **Build integration**: default `XPU_USE_ONEDNN` to ON when `find_package(DNNL QUIET)` finds the cmake_shim dnnl package (an explicit `-DXPU_USE_ONEDNN=OFF` still wins); without this the superbuild b70 configure left the oneDNN gate OFF. |
| `p22_xpu-vae-perf-opt_tests_test_vae_perf_opt.cpp.patch` | **Test fixes** (the NIMNIM test had never been compiled): ① default precision is BF16 (README) — set FP32 explicitly before the "FP32 disables" check; ② conv3d fallback call missed the `output` argument; ③ conv1d case: `out_L = L - Kw + 1 = 3` (was 2) and `out[4]` → `out[6]` (the 6-element write overran the 4-element array); ④ conv3d case output buffer 12 → 24 elements (stack-buffer overflow, ASAN-found: "stack smashing detected"); 5️⃣ causal attention oracle hard-coded p0 = 1.0 instead of exp(s0 − max); ⑥ RVQ tests: per-quantizer codebook ([num_quantizers, codebook_size, codebook_dim]) + channel-major [B, latent_dim, Ta] layout per the header/device kernel/xpu-audio-vae-encode; `cb2[4]` → `cb2[8]` (the reference reads 8 entries); ⑦ `reinterpret_cast<sycl::queue*>(nullptr)` (g++ rejects) → a default `sycl::queue` object. |
| `p22_xpu-superbuild_cmake_module_config.cmake.patch` | Register the new `xpu-vae-perf-opt` module (`MODULE_xpu_vae_perf_opt_*`, appended to `XPU_SUPERBUILD_MODULES`). |
| `p22_xpu-superbuild_CMakeLists.txt.patch` | Register `xpu_sparse_attn_test` and `xpu_vae_perf_opt_test` in the CTest host-test list (16 tests). |
| `p22_xpu-superbuild_common_sycl_sycl.hpp.patch` | Extend the host-only SYCL stub so the new module sources build with the superbuild host target: `sycl::min/max`, single-arg `group_barrier`, `sub_group::get_group_linear_id/get_group_linear_range`, `nd_item::get_group_linear_id`, `queue::fill(T*, const T&, size_t)`, `queue::parallel_for(nd_range<Dims>)`, `device`/`context`/`info::device::local_mem_size`/`get_info`, `queue::get_device/get_context/is_in_order`, `usm::alloc`/`get_pointer_type`, USM malloc/free overloads. |

## Version / provenance

- NIMNIM delivery: `xpu-vae-perf-opt-impl.tar.gz` (sha256 2eca072a3c8fdc3b344914b0fd615ad1a3e22d1cc892e7393acaa3f08f5b1034),
  `xpu-sparse-attn-impl.tar.gz` (sha256 8f54f485685d76348b9e032c5014f7a8e56e4017ee5c16955ba3a1c841afe735);
  their `NOTES-IMPL.md` (2026-12-23) document the unverified API assumptions / SLM budget / runbooks.
- Toolchain on B70: oneAPI DPC++ 2026.2.1 (icpx), oneDNN 2026.1.1 (dnnl 3.13), cmake 3.28, g++ 13.
- No GPU kernel was executed in phase 22; all validation is compile/link + CPU host tests only.
