# Static Audit Report — XMX Fast-Path Integration (msg_8967f3722682)

Audit scope: `xpu-qwen3vl-encoder`, `xpu-video-vae-encode`, `xpu-audio-vae-encode`,
`xpu-av-vd`, `xpu-xmx-kernels` — all modules touched by the XMX fast-path
integration handoffs. Environment: no DPC++ compiler / Arc B70 available, so this
is a **static, compile-readiness audit only** (brace balance, include checks,
API signature consistency, CMake conditions, fallback paths, workspace bounds).

---

## 1. Bugs Found and Fixed

| # | Module | File | Bug | Severity | Fix |
|---|--------|------|-----|----------|-----|
| 1 | xpu-xmx-kernels | `src/kernels/xmx_gemm_convrot.cpp:135` | Extra `}  // namespace` prematurely closed `xpu_xmx`, placing `XmxKernels::gemm_convrot_int8_bf16_out` and `gemm_int8_bf16_out` **outside** the namespace (compile error: unknown namespace scope). Also a second `}  // namespace xpu_xmx` at EOF tried to close an already-closed namespace. | Critical (compile fail) | Deleted the stray `}  // namespace` line; `XmxKernels::` methods now correctly inside `namespace xpu_xmx`. |
| 2 | xpu-qwen3vl-encoder | `src/qwen3vl_encoder_xpu.cpp` QK RMSNorm+RoPE | XMX `rmsnorm_rope_inplace(rot_dim=0)` does RMSNorm only, no RoPE. The `&&`-chained XMX calls had two bugs: (a) if XMX succeeded for q but failed for k, `xmx_ok=false` and scalar re-applied RMSNorm to q (**double RMSNorm**); (b) even when both XMX calls succeeded, M-RoPE was never applied. | Critical (numerical corruption) | Removed XMX from QK RMSNorm+RoPE entirely; kept scalar `launch_qk_rmsnorm_mrope_bf16` which does RMSNorm+RoPE together as xuan intends. XMX now only used for GEMMs and SwiGLU. |
| 3 | xpu-qwen3vl-encoder | `src/qwen3vl_encoder_xpu.cpp` | Missing `#include "xmx_kernels.hpp"` — `xpu_xmx::XmxConfig`/`XmxKernels` undefined when `XPU_USE_XMX_KERNELS` defined. | High (compile fail) | Added conditional include. |
| 4 | xpu-video-vae-encode | `src/video_vae_encode_xpu.cpp` | Missing `#include "xmx_kernels.hpp"` — same issue. | High (compile fail) | Added conditional include. |
| 5 | xpu-video-vae-encode | `src/video_vae_encode_xpu.cpp` | `for_each_1d(q, n, ...)` called unqualified but lives in `xpu_vae::sycl_kernels` namespace. | High (compile fail) | Qualified as `xpu_vae::sycl_kernels::for_each_1d(...)`. |
| 6 | xpu-video-vae-encode | `src/video_vae_encode_xpu.cpp` | Used `std::bit_cast` in bf16 conversion helpers but module is C++17 (`std::bit_cast` is C++20). | High (compile fail) | Replaced with `std::memcpy`-based conversion (C++17 compatible). |
| 7 | xpu-audio-vae-encode | `src/audio_vae_encode_xpu.cpp` | Missing `#include "xmx_kernels.hpp"` — same issue. | High (compile fail) | Added conditional include. |
| 8 | xpu-audio-vae-encode | `src/audio_vae_encode_xpu.cpp` | `xcfg`, `xmx`, `xerr`, `xmx_enabled` declared but unused (XMX conv1d/snake calls not yet filled in — placeholder per handoff). | Medium (warning) | Added `(void)` casts with explanatory comment. |

---

## 2. Brace Balance Check (all files)

| File | Status |
|------|--------|
| xpu-qwen3vl-encoder/include/qwen3vl_encoder_xpu.hpp | OK |
| xpu-qwen3vl-encoder/src/qwen3vl_encoder_xpu.cpp | OK |
| xpu-qwen3vl-encoder/CMakeLists.txt | OK |
| xpu-video-vae-encode/include/video_vae_encode_xpu.hpp | OK |
| xpu-video-vae-encode/src/video_vae_encode_xpu.cpp | OK |
| xpu-video-vae-encode/CMakeLists.txt | OK |
| xpu-av-vd/include/xpu_av_vd_xpu.hpp | OK |
| xpu-av-vd/CMakeLists.txt | OK |
| xpu-audio-vae-encode/include/xpu_audio_vae_encode_xpu.hpp | OK |
| xpu-audio-vae-encode/src/audio_vae_encode_xpu.cpp | OK |
| xpu-audio-vae-encode/CMakeLists.txt | OK |
| xpu-xmx-kernels/include/xmx_kernels.hpp | OK |
| xpu-xmx-kernels/src/kernels/xmx_gemm_convrot.cpp | OK (was -1, fixed) |
| xpu-xmx-kernels/src/kernels/xmx_rmsnorm_rope.cpp | OK |
| xpu-xmx-kernels/src/kernels/xmx_swiglu.cpp | OK |
| xpu-xmx-kernels/src/onednn/xmx_conv1d.cpp | OK |
| xpu-xmx-kernels/src/onednn/xmx_conv3d.cpp | OK |
| xpu-xmx-kernels/src/onednn/xmx_snake_attn.cpp | OK |

---

## 3. API Signature Consistency (XMX → module call sites)

Verified against `xpu-xmx-kernels/include/xmx_kernels.hpp`:

| Module | XMX call | Signature match |
|--------|----------|-----------------|
| qwen3vl-encoder | `gemm_int8_bf16_out(act, M, K, a_scale, w, w_scale, bias, out, N, q, &err)` | ✅ matches |
| qwen3vl-encoder | `gemm_convrot_int8_bf16_out(act, M, K, w, w_scale, bias, out, N, q, &err)` | ✅ matches |
| qwen3vl-encoder | `swiglu_gated_residual(gate, up, x, gate_res, value, out, n, q, &err)` | ✅ matches |
| video-vae-encode | `conv3d_bf16(input, N, C, T, H, W, weight, Cout, Kt, Kh, Kw, bias, output, &oT, &oH, &oW, q, &err)` | ✅ matches |

---

## 4. Fallback Path Review

| Module | XMX disabled (`use_xmx=false`) | XMX error at runtime |
|--------|-------------------------------|----------------------|
| qwen3vl-encoder | All scalar SYCL kernels (unchanged behavior) | `xmx_ok=false` → scalar kernel per-op |
| video-vae-encode | Scalar `launch_causal_conv3d` | `xmx_ok=false` → scalar conv3d |
| audio-vae-encode | All scalar SYCL kernels | N/A (XMX calls not yet filled in — placeholder) |
| av-vd | Scalar SYCL (no XMX calls yet — stub decode) | N/A |

All fallback paths preserve scalar correctness-first behavior. No silent failures.

---

## 5. Workspace Bounds & Device Pointer Review

| Module | Workspace bounds | Device pointers only | Pinned staging | ≤ 98,304 WI |
|--------|-----------------|---------------------|----------------|-------------|
| qwen3vl-encoder | `plan_device_bytes()` worst-case (weights + activations + slack) | ✅ kernels see device pointers only | ✅ stage() single device copy | ✅ `for_each_1d` batching |
| video-vae-encode | `plan_memory_bytes()` per tile/chunk | ✅ `malloc_device` USM | ✅ 32 MiB pinned staging tile | ✅ `for_each_1d` batching |
| audio-vae-encode | `encode_workspace_bounds()` + `check_workspace_bounds()` per-slice | ✅ kernels see device pointers only | ✅ stage() single device copy | ✅ `for_each_1d` batching |
| av-vd | `plan_device_bytes()` | ✅ | ✅ | ✅ |

Audio VAE encode has the strictest bounds enforcement: `check_workspace_bounds()` verifies every sub-buffer is within `[0, workspace_bytes)` and non-overlapping before any kernel launch — directly addressing the prior OOB / `xe ccs engine reset` incident.

---

## 6. Buffer Lifetime Review

| Module | Lifetime rule | Status |
|--------|--------------|--------|
| qwen3vl-encoder | Weights staged once at `stage()`, freed at `release()`; activations reused across layers | ✅ |
| video-vae-encode | Weights freed at `release()`; activations freed per tile/chunk via `free_all()` | ✅ (ad-hoc allocator — integrator should wire to VMM pool) |
| audio-vae-encode | Workspace is caller-provided; `stage()` records buffer but does not own it | ✅ caller manages lifetime |
| av-vd | Weights freed at `release()`; decode workspace via VmmStagingAllocator arena | ✅ |

---

## 7. CMake Conditions Review

| Module | `XPU_USE_XMX_KERNELS` off | `XPU_USE_XMX_KERNELS` on |
|--------|---------------------------|--------------------------|
| qwen3vl-encoder | `XMX_KERNELS_SRCS` empty → scalar only | XMX sources compiled, include path added |
| video-vae-encode | `XMX_KERNELS_SRCS` empty → scalar only | `xmx_conv3d.cpp` compiled, include path added |
| audio-vae-encode | `XMX_KERNELS_SRCS` empty → scalar only | `xmx_conv1d.cpp` + `xmx_snake_attn.cpp` compiled |
| av-vd | `XMX_KERNELS_SRCS` empty → scalar only | `xmx_conv1d.cpp` + `xmx_conv3d.cpp` + `xmx_snake_attn.cpp` compiled |

All CMake conditions are properly guarded; undefined `XMX_KERNELS_SRCS` expands to empty (safe).

---

## 8. Tarballs Delivered (corrected)

| Tarball | Contents |
|---------|----------|
| `xpu-xmx-kernels.tar.gz` | Fixed `xmx_gemm_convrot.cpp` namespace bug + all XMX kernels |
| `xpu-qwen3vl-encoder.tar.gz` | XMX GEMM/SwiGLU integration + QK RMSNorm+RoPE scalar fix |
| `xpu-video-vae-encode.tar.gz` | XMX conv3d integration + C++17-compatible bf16 conversion |
| `xpu-av-vd.tar.gz` | `use_xmx` config flags for audio VAE decode + video VAE decoder |
| `xpu-audio-vae-encode.tar.gz` | XMX placeholder + workspace bounds safety |
| `xpu-superbuild.tar.gz` | Updated `module_config.cmake` + `module_index.md` |

---

# Final Integration Manifest / Status

| Module | Dir | Item | API | Status | Needs B70 | Needs Weights | Needs Gold | Known Limitations | Next Step |
|--------|-----|------|-----|--------|-----------|---------------|------------|-------------------|-----------|
| VMM / staging allocator | `xpu-vmm-staging-allocator` | new | `VmmArena`, `PinnedStaging`, `VmmStagingAllocator`, `check_memory_budget()` | Delivered | No | No | No | Host-only | Integrate into stage_runtime (done P1) |
| TE/VAE stage() runtime | `xpu-te-vae-stage-runtime` | 60 | `stage_qwen3vl_encoder`, `stage_video_vae_encoder`, ... | Delivered | No | No | No | Host-only | — |
| Video VAE encoder | `xpu-video-vae-encode` | 17 | `VideoVaeEncoderXpu::load/stage/encode_video_f32` | Delivered (scalar) | Yes | Yes | Yes | conv3d is scalar SYCL; XMX fast path added but unverified | B70: swap conv3d to oneDNN/XMX; parity vs ComfyUI |
| Qwen3-VL TE | `xpu-qwen3vl-encoder` | 23 | `Qwen3VLEncoderXpu::open_and_probe/stage/encode` | Delivered (scalar + XMX GEMM) | Yes | Yes | Yes | QK RMSNorm+RoPE stays scalar (RoPE needed); XMX GEMM unverified | B70: enable `-DXPU_USE_XMX_KERNELS`, verify relL2 ≤ 2e-3 |
| AddGuide/multiref | `xpu-addguide-multiref` | 25 | `xpu_addguide` namespace | Delivered | No | No | Yes | — | — |
| Ref2VA bf16 attention | `xpu-bf16-attn` | 26 | `xpu_bf16_attn` namespace | Delivered (scalar + XMX attention) | Yes | No | Yes | XMX attention unverified | B70: verify relL2 ≤ 4e-3 |
| Audio VAE + video VAE decoder | `xpu-av-vd` | 27 | `AudioVaeXpu`, `VideoVaeDecoderXpu` | Partial (stub decode + XMX flags) | Yes | Yes | Yes | `decode()`/`decode_chunk()` are stubs; XMX flags added but not wired | B70: fill in decode implementation, wire XMX conv1d/snake/conv3d/attention |
| Long-context | `xpu-longctx` | 30 | `xpu_longctx` namespace | Delivered (scalar + XMX attention) | Yes | No | Yes | XMX unverified | B70: verify |
| Fusion kernels | `xpu-fusion` | 31 | `xpu_fusion` namespace | Delivered (scalar + XMX GEMM/RMSNorm) | Yes | No | Yes | XMX int8 GEMM unverified | B70: verify relL2 ≤ 3e-3 |
| Pipeline skeleton | `xpu-pipeline` | 33 | `Pipeline`, `PipelineConfig`, module interfaces | Delivered | No | No | No | — | — |
| Missing modules | `xpu-missing-modules` | 35 | `QwenTokenizer`, `SamplerScheduler`, `Muxer` | Delivered | No | No | No | Mux needs ffmpeg binary | — |
| LoRA/upscale | `xpu-lora-upscale` | 37 | `xpu_lora_upscale` namespace | Delivered | Yes | Yes | Yes | — | B70: verify |
| Conditioning | `xpu-conditioning` | 40 | `xpu_conditioning` namespace | Delivered | No | No | No | — | — |
| Preprocess | `xpu-preprocess` | 42 | `xpu_preprocess` namespace | Delivered | No | No | No | — | — |
| Elementwise | `xpu-elementwise` | 44 | `xpu_elementwise` namespace | Delivered | No | No | No | — | — |
| Pipeline integration | `xpu-pipeline-integration` | 46 | `build_and_inject_host_modules`, `run_integration` | Delivered | No | No | No | Device modules are stubs on host | — |
| CLI runner | `xpu-cli-runner` | new | `CLIConfig`, `CLIRunner`, `run_cli_main` | Delivered | No | No | No | Host stub mode only on this env | B70: `-DXPU_CLI_USE_REAL_MODULES=ON` |
| Validation harness | `xpu-validation-harness` | 48 | `python/harness_core.py`, `parity_check.py` | Delivered | No | No | No | — | Run on B70 |
| XMX kernels | `xpu-xmx-kernels` | 50 | `XmxKernels` (GEMM, RMSNorm, SwiGLU, conv, snake, attention) | Delivered (host reference + stubs) | Yes | No | No | Device bodies are stubs; brace bug fixed | B70: replace stubs with real SYCL/joint_matrix |
| LoRA/upscale SYCL kernels | `xpu-lora-upscale-sycl-kernels` | 52 | `xpu_lora_fold_kernels`, ... | Delivered | Yes | No | No | — | B70: verify |
| Cond+elem SYCL kernels | `xpu-conditioning-elementwise-sycl-kernels` | 54 | ... | Delivered | Yes | No | No | — | B70: verify |
| AddGuide SYCL kernels | `xpu-addguide-reinject-sycl-kernels` | 56 | ... | Delivered | Yes | No | No | — | B70: verify |
| ControlNet | `xpu-controlnet` | 58 | `xpu_controlnet` namespace | Delivered | No | No | Yes | — | — |
| TE/VAE stage() runtime | `xpu-te-vae-stage-runtime` | 60 | ... | Delivered | No | No | No | — | — |
| CLI runner | `xpu-cli-runner` | new | ... | Delivered | No | No | No | — | — |
| ComfyUI gold probe | `xpu-comfyui-gold-probe` | new | Python gold probe/parity scripts | Delivered | No | Yes | Yes | Parse-only off-B70 | Run on B70 with gold |
| Sparse attention | `xpu-sparse-attn` | 19 | `xpu_sparse_attn` namespace | Delivered | Yes | No | Yes | — | B70: verify |
| **Audio VAE encoder (NEW)** | `xpu-audio-vae-encode` | new | `AudioVaeEncoderXpu::probe/stage/encode` | Delivered (scalar + workspace bounds) | Yes | Yes | Yes | XMX conv1d/snake placeholder (not wired); RVQ/AttNProjection FP32 scalar | B70: wire XMX conv1d/snake; verify latent relL2 ≤ 1e-2/1.5e-2 |

Status legend: **Delivered** = source complete, not compiled here; **Partial** = some functions are stubs; **Host-only** = can run on host without B70.

---

# B70 Verification Runbook

## Prerequisites (B70 build host)
- Intel oneAPI 2026.2 (`icpx`/`dpcpp`, level_zero or OpenCL GPU backend)
- oneDNN 2026.1
- CMake ≥ 3.24, Ninja
- Public model weights (safetensors) in a `weights/` directory — **no private paths/keys**
- ComfyUI/torch gold outputs (owner venv, read-only) — for parity only

## Step 1: Source oneAPI
```bash
source /opt/intel/oneapi/setvars.sh
```

## Step 2: Build all modules (host + SYCL)
```bash
cd /home/node/.orca/bots/bot-2/xpu-superbuild
./build_all.sh b70 -DXPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=/path/to/xpu-xmx-kernels
```
Or per-module:
```bash
cmake -S xpu-qwen3vl-encoder -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DXPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=/path/to/xpu-xmx-kernels
ninja -C build -j$(nproc)
```

## Step 3: Host unit tests (no GPU)
```bash
./test_all.sh host
```
Or per-module test binaries:
```bash
./build/xpu_audio_vae_encode_test   # workspace bounds safety
./build/xpu_qwen3vl_encoder_test    # if test target exists
```

## Step 4: B70 device tests
```bash
./test_all.sh b70
```

## Step 5: Parity vs ComfyUI gold (owner venv, read-only)
```bash
cd /home/node/.orca/bots/bot-2/xpu-validation-harness
python3 python/harness_core.py --root /home/node/.orca/bots/bot-2 --build b70 --test b70
```

### Per-module parity targets
| Module | relL2 target | Notes |
|--------|-------------|-------|
| Qwen3-VL TE | ≤ 2e-3 full output, ≤ 3e-3 per layer | Text only |
| Audio VAE encode | ≤ 1e-2 tight / ≤ 1.5e-2 loose latent | Round-trip with decode ≤ 1.5e-2 waveform |
| Video VAE encode | ≤ 3e-3 per layer, ≤ 1e-4 single-frame bypass | 512×768 / 1344×768 |
| Audio VAE decode | ≤ 1.5e-2 waveform | Existing baseline |
| Video VAE decoder | ≤ 3e-3 per chunk | Pixel relL2 |
| Fusion | ≤ 3e-3 per layer | MLP SwiGLU |

## Memory / Timeout / Circuit-Breaker Rules

| Rule | Value | Action on violation |
|------|-------|---------------------|
| VRAM budget | 32 GiB (B70) | `plan_device_bytes()` must report < 29 GiB before allocation; abort if exceeded |
| Per-kernel work-items | ≤ 98,304 | `for_each_1d` enforces; SYCL profiler to verify |
| Timeout per module test | 300 s | `--timeout 300`; abort and mark module as needs-investigation |
| `xe ccs engine reset` | Any occurrence | Stop immediately; check workspace bounds (audio VAE encode: `check_workspace_bounds` must pass) |
| NaN/Inf in output | Any occurrence | Fail test; do not proceed to next module |

## Accident Stop Conditions
Stop the B70 verification run and file a bug if any of:
1. `xe ccs engine reset` (GPU hang) — likely OOB; check `check_workspace_bounds()` / buffer sizes
2. `std::bad_alloc` or `CL_MEM_OBJECT_ALLOCATION_FAILURE` — VRAM overcommit; reduce tile size or batch
3. relL2 exceeds target by 2× — numerical regression; compare scalar vs XMX path
4. Any `XmxKernels` call returns `false` with non-empty `err` — XMX fallback should engage; if it doesn't, check error handling

## Deliverable Locations
- Audit report: this file (`xpu-xmx-static-audit_report.md`)
- Corrected tarballs: `xpu-xmx-kernels.tar.gz`, `xpu-qwen3vl-encoder.tar.gz`, `xpu-video-vae-encode.tar.gz`, `xpu-av-vd.tar.gz`, `xpu-audio-vae-encode.tar.gz`, `xpu-superbuild.tar.gz` in `/home/node/.orca/bots/bot-2/`
- Integration manifest: §8 above

---

## Attribution
Original code, Apache-2.0, derivative of xuan's standalone modules
(https://github.com/yixuzang01-design/xuan) and public Intel oneAPI/oneDNN/SYCL
guidance. Public information only; no ComfyUI code copied; no private files/
keys/personal data.
