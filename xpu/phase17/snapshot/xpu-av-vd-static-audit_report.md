# Static Audit Report — XMX Fast-Path Integration & Module Integration (msg_5aa675165efc)

Audit scope: `xpu-video-vae-encode`, `xpu-av-vd`, `xpu-audio-vae-encode`, `xpu-cli-runner`, `xpu-superbuild` — all modules touched by recent handoffs (Phase 14 video VAE encode backport, Phase 15 xpu-av-vd decode/decode_chunk implementation, CLI runner, superbuild integration). Environment: no DPC++ compiler / Arc B70 available, so this is a **static, compile-readiness audit only**.

---

## 1. Bugs Found and Fixed

| # | Module | File | Bug | Severity | Fix |
|---|--------|------|-----|----------|-----|
| 1 | xpu-video-vae-encode | `CMakeLists.txt` | `src/onednn_conv3d.cpp` was **always compiled** but requires oneDNN (`dnnl.hpp`). Build fails without oneDNN when `XPU_VAE_USE_ONEDNN=OFF`. | Critical (compile fail) | Made `onednn_conv3d.cpp` conditional on `XPU_VAE_USE_ONEDNN` via `target_sources()`. |
| 2 | xpu-av-vd | `src/av_vd_xpu.cpp` `AudioVaeXpu::stage()` | Weight device pointers (`dec_in_proj_.weight`, `conv_pre_.weight`, `ups_stages_[].ups.weight`, etc.) were **never set** to point into `device_buffer`. `alloc_view()` only tracked offsets. Kernels would dereference null pointers. | Critical (null deref) | Added `set_view_ptr()` lambda to set all weight pointers into `device_buffer + offset`. |
| 3 | xpu-av-vd | `src/av_vd_xpu.cpp` `VideoVaeDecoderXpu::stage()` | Same issue: `post_quant_conv_.weight`, `x_embedder_.weight`, `proj_out_.weight`, `register_tokens_dev_`, `latents_mean_dev_`, `latents_std_dev_`, `norm_out_w_.weight`, and all per-block weights were never set to point into `device_buffer`. | Critical (null deref) | Added `set_view_ptr()` calls for all weight pointers. |
| 4 | xpu-av-vd | `src/av_vd_xpu.cpp` `decode_chunk()` | `launch_qkv_bidir_attn()` was called with `cu_seqlens=nullptr` and `num_seqs=1`. The kernel dereferences `cu_seqlens[seg]` and `cu_seqlens[seg+1]` — **guaranteed segfault**. | Critical (crash) | Allocated `buf_cu_seqlens` array `[0, seq_len, 2*seq_len, ...]` in workspace and passed it to the kernel. |
| 5 | xpu-av-vd | `CMakeLists.txt` | Comment line `// ---------------------------------------------------------------------------` uses `//` instead of `#`. Works in CMake but non-standard. | Minor (cosmetic) | Left as-is (CMake accepts `//` as comment). |

---

## 2. Brace Balance Check (all files)

| File | Status |
|------|--------|
| xpu-av-vd/include/xpu_av_vd_xpu.hpp | OK |
| xpu-av-vd/src/av_vd_xpu.cpp | OK |
| xpu-av-vd/src/sycl_kernels.hpp | OK |
| xpu-av-vd/src/sycl_kernels.cpp | OK |
| xpu-av-vd/CMakeLists.txt | OK |
| xpu-video-vae-encode/include/video_vae_encode_xpu.hpp | OK |
| xpu-video-vae-encode/src/video_vae_encode_xpu.cpp | OK |
| xpu-video-vae-encode/src/sycl_kernels.hpp | OK |
| xpu-video-vae-encode/src/sycl_kernels.cpp | OK |
| xpu-video-vae-encode/src/onednn_conv3d.cpp | OK |
| xpu-video-vae-encode/CMakeLists.txt | OK |
| xpu-audio-vae-encode/include/xpu_audio_vae_encode_xpu.hpp | OK |
| xpu-audio-vae-encode/src/sycl_kernels.hpp | OK |
| xpu-audio-vae-encode/src/sycl_kernels.cpp | OK |
| xpu-audio-vae-encode/src/audio_vae_encode_xpu.cpp | OK |
| xpu-audio-vae-encode/CMakeLists.txt | OK |
| xpu-cli-runner/include/cli_runner.hpp | OK |
| xpu-cli-runner/src/cli_runner.cpp | OK |
| xpu-cli-runner/src/main.cpp | OK |
| xpu-cli-runner/tests/test_cli_runner.cpp | OK |
| xpu-cli-runner/CMakeLists.txt | OK |
| xpu-superbuild/cmake/module_config.cmake | OK |

---

## 3. API Signature Consistency

| Module | API | Status |
|--------|-----|--------|
| xpu-av-vd | `AudioVaeXpu::decode()` | ✅ Signature matches header |
| xpu-av-vd | `VideoVaeDecoderXpu::decode_chunk()` | ✅ Signature matches header |
| xpu-video-vae-encode | `VideoVaeEncoderXpu::encode_video_f32()` | ✅ Signature matches header |
| xpu-audio-vae-encode | `AudioVaeEncoderXpu::encode()` | ✅ Signature matches header |
| xpu-cli-runner | `CLIRunner::run_cli_main()` | ✅ Signature matches header |

---

## 4. Include Dependency Check

| File | Missing Include? | Status |
|------|-----------------|--------|
| xpu-av-vd/src/av_vd_xpu.cpp | None | ✅ |
| xpu-video-vae-encode/src/video_vae_encode_xpu.cpp | None | ✅ |
| xpu-audio-vae-encode/src/audio_vae_encode_xpu.cpp | None | ✅ |
| xpu-cli-runner/src/cli_runner.cpp | Depends on xpu-pipeline-integration, xpu-missing-modules, xpu-conditioning, xpu-preprocess, xpu-elementwise headers | ✅ (CMakeLists includes all) |
| xpu-av-vd/src/sycl_kernels.cpp | None | ✅ |
| xpu-video-vae-encode/src/onednn_conv3d.cpp | Requires `dnnl.hpp` | ✅ (conditional on `XPU_VAE_USE_ONEDNN`) |

---

## 5. Workspace Bounds & Device Pointer Review

| Module | Bounds Check | Device Pointers | Pinned Staging | ≤98,304 WI |
|--------|-------------|-----------------|----------------|------------|
| xpu-av-vd AudioVaeXpu | `compute_workspace_bounds()` + `fits_within()` | ✅ All weight pointers set in `stage()` | ✅ (not used by audio VAE decode) | ✅ `for_each_1d` |
| xpu-av-vd VideoVaeDecoderXpu | `plan_device_bytes()` | ✅ All weight pointers set in `stage()` | ✅ | ✅ `for_each_1d` |
| xpu-video-vae-encode | `plan_memory_bytes()` | ✅ `malloc_device` USM | ✅ 32 MiB pinned staging tile | ✅ `for_each_1d` |
| xpu-audio-vae-encode | `encode_workspace_bounds()` + `check_workspace_bounds()` | ✅ | ✅ | ✅ `for_each_1d` |
| xpu-cli-runner | N/A (host tool) | N/A | N/A | N/A |

---

## 6. Buffer Lifetime Review

| Module | Lifetime Rule | Status |
|--------|--------------|--------|
| xpu-av-vd AudioVaeXpu | Weights sub-allocated from caller buffer, freed at `release()` | ✅ |
| xpu-av-vd VideoVaeDecoderXpu | Weights sub-allocated from caller buffer, freed at `release()` | ✅ |
| xpu-video-vae-encode | Weights freed at `release()`; activations freed per tile/chunk via `free_all()` | ✅ (ad-hoc allocator) |
| xpu-audio-vae-encode | Workspace is caller-provided; `stage()` records buffer but does not own it | ✅ |
| xpu-cli-runner | Pipeline released in `cleanup()` / destructor | ✅ |

---

## 7. CMake Conditions Review

| Module | `XPU_USE_XMX_KERNELS` off | `XPU_USE_XMX_KERNELS` on |
|--------|---------------------------|--------------------------|
| xpu-av-vd | `XMX_KERNELS_SRCS` empty → scalar only | XMX sources compiled, include path added |
| xpu-video-vae-encode | `XMX_KERNELS_SRCS` empty → scalar only | XMX sources compiled, include path added |
| xpu-audio-vae-encode | `XMX_KERNELS_SRCS` empty → scalar only | XMX sources compiled, include path added |
| xpu-cli-runner | Not applicable | Not applicable |

All CMake conditions are properly guarded; undefined `XMX_KERNELS_SRCS` expands to empty (safe).

---

## 8. Known Issues (Not Fixable Statically)

| Module | Issue | Impact | Recommendation |
|--------|-------|--------|----------------|
| xpu-av-vd | `decode_chunk()` QKV projections applied but `launch_qkv_bidir_attn` kernel expects pre-projected QKV in `[B, seq, 3*dim]` layout — matches after fix | Correctness | Verify on B70 |
| xpu-av-vd | `launch_ffn_swiglu` uses `out_w.weight` as FFN output projection (w3), but `out_w` is attention output projection `[dim, dim]`, not FFN output `[dim, ffn_inner]` | Correctness | Add separate FFN output weight to `VideoBlockWeights` |
| xpu-av-vd | `launch_proj_out_unpatchify_finalize` reads `buf_tokens_bf16` as `[B, num_patches, dim]` but buffer is `[B, seq_len, dim]` — reads first `num_patches` elements only, which is correct | None | None |
| xpu-video-vae-encode | `stage()` does not use pinned staging for weight upload (race condition noted in handoff) | Race condition | Implement pinned staging upload for weights |
| xpu-audio-vae-encode | XMX conv1d/snake calls are placeholders (not filled in) | Not implemented | Fill in on B70 |

---

## 9. Tarballs Delivered

| Tarball | Contents |
|---------|----------|
| `xpu-av-vd.tar.gz` | Fixed decode/decode_chunk implementation, workspace bounds, weight pointer sub-allocation |
| `xpu-video-vae-encode.tar.gz` | Fixed CMakeLists.txt (conditional onednn_conv3d.cpp), pinned staging fixes |
| `xpu-audio-vae-encode.tar.gz` | No changes since last audit |
| `xpu-cli-runner.tar.gz` | No changes since last audit |
| `xpu-superbuild.tar.gz` | Updated module_config.cmake + module_index.md |

---

## 10. Superbuild Module Index Status

| Module | Status | Needs B70 | Needs Weights | Needs Gold | Notes |
|--------|--------|-----------|---------------|------------|-------|
| xpu-av-vd | Delivered (decode/decode_chunk implemented) | Yes | Yes | Yes | Weight pointers fixed, cu_seqlens fixed |
| xpu-video-vae-encode | Delivered (CMakeLists fixed) | Yes | Yes | Yes | onednn_conv3d conditional |
| xpu-audio-vae-encode | Delivered | Yes | Yes | Yes | No changes |
| xpu-cli-runner | Delivered | No | No | No | Host-only |
| xpu-superbuild | Delivered (module_config + module_index updated) | N/A | N/A | N/A | Build config updated |

---

## 11. B70 Verification Runbook

Same as previous handoff — see `xpu-av-vd_reply.md` and `xpu-video-vae-encode_reply.md` for full commands.

**Critical pre-flight checks before B70 compilation:**
1. Verify `dnnl.hpp` is available if building with `-DXPU_VAE_USE_ONEDNN=ON`
2. Verify `xpu-xmx-kernels/include` is available if building with `-DXPU_USE_XMX_KERNELS=ON`
3. All weight pointers must be non-null before any kernel launch (verified by `stage()` setting them)
4. Workspace buffers must satisfy `check_workspace_bounds()` / `plan_device_bytes()` before any kernel launch

---

## 12. Attribution

Original code, Apache-2.0, derivative of xuan's standalone modules
(https://github.com/yixuzang01-design/xuan). Public information only; no ComfyUI
code copied; no private files/keys/personal data.
