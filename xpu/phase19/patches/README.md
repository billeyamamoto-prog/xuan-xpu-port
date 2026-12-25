# Phase 19 patches (item 87) — relative to `xpu/phase18/snapshot/`

Each `p19_<module>_<path>.patch` is a unified diff (`git apply -p1` from the
snapshot root) against the phase 18 snapshot. Applying all 26 patches to the
phase 18 snapshot reproduces `xpu/phase19/snapshot/` byte-exactly (checked).

## Group A — the 4 pre-existing host test failures

| patch | problem | fix |
|---|---|---|
| `p19_xpu-cross-attn-grounding_src_cross_attn_grounding_xpu.cpp.patch` | `plan_device_bytes()` accumulated `cached_kv_bytes_ +=` without reset and `stage()` re-planned for `(max_seq_len, max_ref_len)` while the caller staged a buffer planned for `(S, S_ref)` → "device buffer too small" | `plan_device_bytes()` sets (not adds) `out_bytes_`/`cached_kv_bytes_` from the requested shape; `stage()` reuses the last plan's (clamped) sizes, 256-byte-aligned slices, no hidden re-plan; `stage()` only plans the maxima if no plan was made |
| `p19_xpu-cross-attn-grounding_tests_test_cross_attn_grounding.cpp.patch` | KV cache test compared the never-written local `ck`/`cv` vectors | compare via the returned `ck_dev`/`cv_dev` pointers |
| `p19_xpu-addguide-reinject-sycl-kernels_src_kernels_xpu_common.cpp.patch` | `ref_reinject_step_video()` read `token_grid_mask[i]` with `i < vp` for only the first token; latent is `[C, T, vp]` (ncthw) and the mask is `[T, vp]` — tokens t≥1 were never anchored | index `token_grid_mask + t*vp + i`, latent `(c*T + t)*vp + i` over all T tokens |
| `p19_xpu-addguide-reinject-sycl-kernels_tests_test_reinject_kernels.cpp.patch` | (a) expected 5 frames → latent_t=1 (17k+5: cf=5 → k=0 → latent_t=2; still is <5 frames, cf. `xpu-preprocess sample_ref_video` test); (b) the "all anchored" mask vector only had `T*vp`... it needs one `[T, vp]` grid (all tokens), old fixture had only one row of zeros | expect latent_t=2 for 5 frames; mask is `[T, vp]` |
| `p19_xpu-audio-vae-encode_tests_test_audio_vae_encode.cpp.patch` | `buf_wave_pad.bytes` expectation used the raw count `bs*1*(T+6)*4 = 5,120,096`; `WorkspaceSlice::bytes` is 256-byte aligned (`align_up_sz`) = 5,120,256 (the same test checks "all slices 256-byte aligned") | expect `align_up_sz(raw, 256)` |
| `p19_xpu-lora-upscale-sycl-kernels_src_kernels_xpu_common.cpp.patch` | `ref_hadamard_convrot_f32(group=256)` with K=64 wrote 256 elements per 64-float row → heap corruption (`malloc(): corrupted top size`, exit 134) | guard: a group must divide K and be ≤ K; otherwise fall back to the ConvRot group the INT8 layout uses (64 when K%64==0, else K); scale 1/sqrt(group) |
| `p19_xpu-lora-upscale-sycl-kernels_tests_test_lora_upscale_kernels.cpp.patch` | bf16 RNE "ties" 0.5/1.5/2.5/3.5 are exact in bf16 (not ties); `fold_target_inplace` fixture passed convrot_group=256 > K=64 | exact-value checks + real ties (1+2^-8→1, 1+2^-7+2^-8→1+2^-6); fixture convrot_group=64 (must divide K); reference uses the same group |
| `p19_xpu-lora-upscale-sycl-kernels_src_kernels_lora_fold_kernels.cpp.patch` | `fold_target_inplace` validated target pointers before the documented `strength==0` short-circuit → the strength==0 test (null target) failed | short-circuit first |
| `p19_xpu-lora-upscale-sycl-kernels_src_kernels_upscaler_3d_kernels.cpp.patch` | Stage C host reference: `patch_dim=24` but `ref_patch_embed` packs `C*4=96` floats/row (heap overflow); `ref_conv3d_l3_gemm` read `in_ch*27` per in_ch-wide row; `ref_temporal_conv` indexed the token buffer with plane=`H*W` strides; `ref_post_norm_conv_out` wrote `out_ch=96` into 24-wide rows and clobbered in-place; `ref_pixel_shuffle_2x` indexed input channel `c*4+sub` on a C-channel buffer; placeholder weights were nullptr (dereferenced) and all-zero placeholders gave zero output | fix sizes/guards/aliasing to the actual buffer shapes, deterministic non-zero placeholder weights (identity-ish) and pre_shuffle C_out*4 channels; real Stage C weights remain a Phase 20 GPU item |

## Group B — superbuild completion (item 87)

| patch | change |
|---|---|
| `p19_xpu-fusion_CMakeLists.txt.patch`, `p19_xpu-fusion_src_sycl_fusion_kernels.cpp.patch` | genex `Intel` → `Intel,IntelLLVM` (+ `-fsycl` link option for IntelLLVM); `__sycl_inline__` fallback macro for the real oneAPI headers; XMX macro (`XPU_USE_XMX_KERNELS=1`) when the XMX dir is given |
| `p19_xpu-lora-upscale_CMakeLists.txt.patch` | genex `Intel` → `Intel,IntelLLVM` (+ `-fsycl` link option) |
| `p19_xpu-{audio-vae-encode,av-vd,bf16-attn,cross-attn-grounding,longctx,qwen3vl-encoder,video-vae-encode}_CMakeLists.txt.patch` | `add_compile_definitions(XPU_USE_XMX_KERNELS=1)` when `XPU_USE_XMX_KERNELS AND XMX_KERNELS_DIR` — the sources guard the fast path with `#ifdef XPU_USE_XMX_KERNELS`, which the old CMake never defined |
| `p19_xpu-longctx_include_xpu_longctx_xpu.hpp.patch`, `p19_xpu-longctx_src_sycl_kernels.cpp.patch` | add `LongCtxConfig::causal` (the XMX call referenced an undeclared `cfg.causal` once the XMX macro was really defined); thread `causal` into the scalar kernel so both paths honour the same mask |
| `p19_xpu-cli-runner_src_cli_runner.cpp.patch`, `p19_xpu-cli-runner_include_cli_runner.hpp.patch` | `run_with_timeout` detached a worker holding references to stack-local strings and `*this` → intermittent SIGSEGV (~1 in 3 runs, observed; dmesg CPU traps). Now the worker gets a `shared_ptr<Pipeline>` + config copy + heap-owned result slot and the caller always joins; `run()` split into `run_body()` for the shared path |
| `p19_xpu-superbuild_CMakeLists.txt.patch` | cmake_shim auto-detection (XPU_USE_CMAKE_SHIM), CTest registration of the 13 host-stub test executables |
| `p19_xpu-superbuild_cmake_module_config.cmake.patch` | `XPU_USE_CMAKE_SHIM`/`XPU_SYCL_CMAKE_SHIM_DIR` prepend to `CMAKE_MODULE_PATH`/`CMAKE_PREFIX_PATH`; `XPU_USE_XMX_KERNELS` default ON with `XMX_KERNELS_DIR=<snapshot>/../xpu-xmx-kernels` when present; fusion STD 20 / lora-upscale STD comment |
| `p19_xpu-superbuild_CMakePresets.json.patch` | `jobs: ${logicalProcessors}` is invalid in CMake 3.28 buildPresets → `jobs: 6` |

## Not in patches (snapshot-only additions)

`xpu-superbuild/cmake_shim/` (FindSYCL.cmake, dnnl/dnnl-config.cmake alias,
README.md) and `xpu-superbuild/scripts/phase19_setup_shim.sh` are new files in
`xpu/phase19/snapshot/`; they are not patches against phase 18.
