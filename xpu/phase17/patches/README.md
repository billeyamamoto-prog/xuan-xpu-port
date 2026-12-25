# Phase 17 patches — B70 SYCL (icpx -fsycl) build fixes

Each `p17_<module>.patch` is a unified diff **against the Phase-16 snapshot**
(`xpu/phase16/snapshot/`), with `a/` / `b/` prefixes, i.e. apply from a copy of
that snapshot root:

```bash
cd /tmp/xuan-xpu-p17
for p in .../xpu/phase17/patches/p17_*.patch; do patch -p1 < "$p"; done
```

All 19 patches apply cleanly (verified with `git apply --check` and by
reconstructing the Phase-17 snapshot byte-for-byte).

| patch | what it fixes |
|---|---|
| `p17_xpu-superbuild.patch` | `common/sycl/sycl.hpp`: (a) defer to the real oneAPI `<sycl/sycl.hpp>` under `icpx -fsycl` using `__has_include_next(<sycl/ext/oneapi/bfloat16.hpp>)` as the "real oneAPI" probe (so module-local stub mappings on `-I` do not fool it), (b) provide the `__hip_bfloat16` storage struct + `cstdint/cstring` in the oneAPI branch, (c) rewrite the host-stub SYCL subset: `submit`/`parallel_for`/`handler`/`range`/`id`/`item`/`nd_item`/`nd_range`/`event`/`local_accessor` (incl. `{range, cgh}` and 2-D proxy)/`no_init`/`sub_group`/`reduce_over_group`/`plus`/`maximum`/`logical_and`/`group_barrier`/`barrier()`/`__sycl_inline__`/`SYCL_EXTERNAL`/`reqd_sub_group_size`. `common/sycl_compat.hpp`: comment only (guard lives in `common/sycl/sycl.hpp`). |
| `p17_xpu-av-vd.patch` | CMake C++17→20 (`std::bit_cast`), `AudioConvT1dView.dilation`, `VideoVaeDecoderConfig.rms_norm_eps`, `compute_workspace_bounds` return type (`AudioDecodeWorkspaceBounds`), `SafetensorsView` default ctor, `pstr(s, i+1, …)` rvalue → local `vi`, `ws()` free helper, `for_each_1d` using-decl, `q` param redefinition in `launch_rmsnorm_qk_rope`/`launch_apply_rope` (renamed `qbuf`/`kbuf`), removed duplicate stub `launch_rmsnorm_qk_rope`, batch `b` shadowing in pixel shuffle, `std::expf`→`std::exp` (float overload) |
| `p17_xpu-video-vae-encode.patch` | CMake C++17→20, `target_compile_options()` before `add_library()` (configure abort), do not force `XPU_VAE_USE_ONEDNN` when user set `-DXPU_VAE_USE_ONEDNN=OFF`, `EncoderSchema` fields (`spatial_downsample_factor`, `temporal_downsample_factor`, `out_channels`), move ctor/assign declarations, `HostTensor` struct (used but never defined), `detail_safetensors` `parse_string(s, i+1, …)` rvalue, `std::expf`→`std::exp` |
| `p17_xpu-audio-vae-encode.patch` | CMake C++17→20, `std::expf`→`std::exp`, `fail` moved into the anon namespace at top (was forward-declared there but defined outside → link error), `void` launches used `return fail(...)` → `fail(...); return;`, `SafetensorsView` default ctor, `pstr(s, i+1, …)` rvalue, `"…" + number` string concat, missing `;` after `require` lambda, test `ceil_div_i32` helper |
| `p17_xpu-qwen3vl-encoder.patch` | free `fail()` helper, `SafetensorsView` default ctor, `metadata()` is a vector (no `.find`) → linear search, `cfg_.te_output_mode` field added, `emb_key` defined (`model.embed_tokens.weight` / `embed_tokens.weight`), `pstr(s, i+1, …)` rvalue, `std::<f>f`→float overloads |
| `p17_xpu-fusion.patch` | CMake C++17→20; `for_each_1d` defined inline in the kernel header (was declared-only → every kernel TU failed); `__builtin_amdgcn_rcpf` (AMD-only) → portable reciprocal; batch `b` shadowed by bias param `b`; launch wrappers returning `sycl::event` from `void` kernels → call + `return {}`; `use_xmx` args missing from kernel header decls; `MlpFusionConfig` driver/kernels struct unification; `launch_fused_downproj_quant_xpu` declaration added; duplicate default args removed |
| `p17_xpu-longctx.patch` | CMake C++17→20, removed spurious `#include "sycl_kernels.hpp"` (file does not exist), `using std::min/max`, `kNegInf` constant defined, `__global` macro, `handler& cgh` for `local_accessor` (SYCL 2020 ctor + `q.submit`), test: no |
| `p17_xpu-sparse-attn.patch` | `using bf16 = __hip_bfloat16`, `using std::bit_cast/min/max`, `handler& cgh` for `local_accessor` (SYCL 2020 ctor + `q.submit`), ill-formed `bit_cast<float>(uint16_t)` → `static_cast` |
| `p17_xpu-bf16-attn.patch` | `__global` macro, `using std::min/max`, `handler& cgh` for `local_accessor` (SYCL 2020 ctor + `q.submit`) |
| `p17_xpu-addguide-multiref.patch` | unqualified `min`/`max` → `std::min/std::max`; `<algorithm>` |
| `p17_xpu-addguide-reinject-sycl-kernels.patch` | `ref_mask_grid_value` used undeclared `y`/`x`; anon-namespace duplicates of header-declared functions removed (ambiguous `keyframe_audio_start_t`); test `sycl::queue{}` temporary → local queue, `nullptr` → `ReinjectState{}` |
| `p17_xpu-cross-attn-grounding.patch` | `q` param redefinition in `launch_cross_attention` (renamed `q_ptr`), `fail()` moved before use, `void` launches returning `fail(...)` → `fail(...); return;`, `plan_device_bytes()` const member assignment (fields `mutable`), `<string>` include, test `sycl::queue{}` temporary → local queue |
| `p17_xpu-conditioning-elementwise-sycl-kernels.patch` | `ConditioningConfig.cond_proj_w` pointer (kernels read `cfg_.cond_proj_w`), bf16 header simplified to one portable struct (`__hip_bfloat16` with `.bits`, guarded helpers), test `y_ref` type fix + local queues |
| `p17_xpu-conditioning.patch`, `p17_xpu-elementwise.patch`, `p17_xpu-controlnet.patch`, `p17_xpu-lora-upscale-sycl-kernels.patch`, `p17_xpu-xmx-kernels.patch` | bf16 storage header: single portable `__hip_bfloat16` struct (with `explicit operator float`), guarded `bf16_raw_bits`/`bf16_from_raw`; lora: `upscale_slab(sycl::queue{}, …)` → local queue, `<array>` include; xmx: `__hip_bfloat16{0}` → `static_cast<uint16_t>(0)` |
| `p17_xpu-missing-modules.patch` | `JValue::obj` → `std::vector<std::pair<std::string, std::unique_ptr<JValue>>>` (libstdc++ static_assert on incomplete `std::pair`), copy → const-ref, `<memory>` |

Notes
- The patches are **relative to `xpu/phase16/snapshot/`**, which itself is the patched
  snapshot from Phase 16 (not the original bot-2 tarballs).
- The Phase-17 snapshot at `xpu/phase17/snapshot/` is exactly the result of applying
  these patches to `xpu/phase16/snapshot/`.
- All edits were made on B70 `/tmp/xuan-xpu-p17` first; bot-2 was not touched.
