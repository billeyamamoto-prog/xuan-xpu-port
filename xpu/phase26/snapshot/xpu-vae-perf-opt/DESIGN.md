# VAE Performance Optimization Design — Intel Arc B70 / oneAPI 2026.2

Module: `xpu-vae-perf-opt/` (new standalone module; existing `xpu/*` paths untouched — additive only).

**Author:** 外鄉人 (Orca). **Status:** PROTOTYPE — no DPC++ compiler / Arc B70 in this environment; host C++20 reference compiles standalone. **Update 2026-12-23:** the returning-false stubs were replaced by oneDNN 2026.1 fast paths (conv/linear/attention GEMMs) + module SYCL epilogue kernels; attention uses oneDNN matmul + online-softmax rather than hand-rolled joint_matrix (rationale in `NOTES-IMPL.md` §2). All device-side code is still **not compiled here** — verify on B70 per `NOTES-IMPL.md` §7–8.

---

## 1. Context — Phase 15 Baseline Problem

Phase 15 B70 measurements (video/audio VAE decode/encode) show XPU roughly at parity with gold CPU wall time:

| Workload | XPU (B70) | Gold CPU | Ratio |
|----------|-----------|----------|-------|
| 39f video VAE decode | ~366 s | ~308 s | ~1.19× slower |
| 124f video VAE decode | ~2988 s | ~2693 s | ~1.11× slower |
| audio decode/encode | FP32-dominated | — | — |

Root causes (from Phase 15 static audit + profiling notes):
1. **Scalar (per-element) loops** instead of XMX matrix pipes (16×16×16 / 32×64×32 bf16 dot, 8×16×32 int8 dot) — compute utilisation ~0.4–0.8 TOPS vs dense sidecar ~120 TOPS.
2. **No shared-local memory (SLM) tiling** → repeated global reads of K/V and weights.
3. **No double buffering** → compute stalls on H2D / weight loads.
4. **FP32 throughout** where bf16 with f32 accumulation suffices (accuracy verified ≤ 3e-3 relL2 vs torch bf16 gold, item 40/44 budgets).
5. **Per-kernel launch overhead** dominates at large S (video decoder attention over 37,740+ tokens).
6. **Audio encode RVQ / AttNProjection** are FP32 scalar loops over codebook — memory bound.

---

## 2. Design Goals

| Goal | Target |
|------|--------|
| Mixed precision | bf16/f16 weights + activations, f32 accumulation, bf16 RNE output cast |
| Conv acceleration | conv3d / conv1d / conv_transpose1d via XMX joint_matrix or oneDNN matmul |
| Linear acceleration | x_embedder / proj_out / AttNProjection via XMX GEMM |
| Attention acceleration | batched oneDNN / XMX joint_matrix attention with online softmax, explicit stride descriptors |
| SwiGLU FFN | gate/up GEMM → swiglu → down_proj GEMM + residual, fused epilogue |
| Audio RVQ | batched bf16 distance over codebook, int32 codes out |
| Launch overhead | batched/fused kernels; ≤ 1 launch per op type per step (vs per-block sidecars) |
| Safety | device pointers only; pinned staging; ≤ 98,304 work-items/launch; no overcommit; workspace bounds checked |
| Fallback | scalar SYCL (existing xpu-av-vd / xpu-video-vae-encode / xpu-audio-vae-encode kernels) preserved bit-exact |

---

## 3. Module Architecture

`xpu-vae-perf-opt/` is a new standalone module that wraps `xpu-xmx-kernels` (joint_matrix / oneDNN) and provides a unified host-callable API:

```
VaePerfOptXpu
 ├─ conv3d_bf16()        → XmxKernels::conv3d_bf16 (oneDNN matmul / joint_matrix)
 ├─ conv1d_bf16()        → XmxKernels::conv1d_bf16
 ├─ conv_transpose1d_bf16() → XmxKernels::conv_transpose1d_bf16
 ├─ linear_bf16()        → XMX GEMM (x_embedder / proj_out / AttNProjection)
 ├─ attention_bf16()     → XmxKernels::attention_bf16 (batched over heads)
 ├─ swiglu_ffn_bf16()    → gemm(gate/up) + swiglu_gated_residual + gemm(down)
 ├─ rvq_quantize_bf16()  → batched bf16 distance, int32 codes, bf16 dequant out
 ├─ attn_projection_bf16() → linear [B,D,Ta] -> [B,C,Ta]
 ├─ f32_to_bf16_dev() / bf16_to_f32_dev()  → boundary conversion
 └─ workspace_bytes() helpers → worst-case bounds before allocation
```

Each method:
- Returns `false` (sets `err`) when XMX is unavailable/disabled → caller falls back to existing scalar SYCL kernels in `xpu-av-vd` / `xpu-video-vae-encode` / `xpu-audio-vae-encode`.
- Validates args, work-item cap ≤ 98,304, workspace bounds.
- No weight overcommit: single pre-allocated device buffer, sub-allocated per op.

### Precision modes

| Mode | Weights | Activations | Accumulation | Output | Use case |
|------|---------|-------------|--------------|--------|----------|
| FP32 | f32 | f32 | f32 | f32 | Baseline, exact |
| BF16 | bf16 | bf16 | f32 | bf16 RNE | XMX joint_matrix, item 44 rounding |
| F16 | f16 | f16 | f32 | f16 RNE | oneDNN, wider range than bf16 |

Conversion overhead (FP32↔bf16 at XMX boundary) is elementwise, ≤ 98,304 work-items per launch, and is overlapped with compute via event chaining where possible.

---

## 4. Per-Op Design

### 4.1 conv3d (video VAE encoder/decoder)

Input `[N, C, T, H, W]`, weight `[Cout, C, Kt, Kh, Kw]`, bias `[Cout]`.
- im2col → `[T_out×H_out×W_out, C×Kt×Kh×Kw]` × `[Cout, C×Kt×Kh×Kw]^T`.
- XMX `joint_matrix` bf16 dot (16×16×16 / 32×64×32), f32 accumulation, single bf16 RNE cast.
- oneDNN matmul primitive as alternative integration path (faster integration, good throughput).
- Tile output channels into L3 (≤ 36 MiB col, ≤ 16 MiB acc).
- Causal front pad = k_t−1 handled by caller (existing xpu-video-vae-encode semantics preserved).
- Workspace: input + weight + 2× output bf16 + 256-byte pad.

### 4.2 conv1d / conv_transpose1d (audio VAE)

Input `[N, C, L]`, weight `[Cout, C, Kw]` (conv1d) or `[C, Cout, Kw]` (transpose).
- XMX `conv1d_bf16` / `conv_transpose1d_bf16` via joint_matrix.
- Audio channels = 32, small L → tile over channels into SLM.
- conv_transpose1d used in decoder upsample stages; stride=2, padding=0.

### 4.3 linear (x_embedder / proj_out / AttNProjection)

Input `[M, K]`, weight `[N, K]^T`, bias `[N]`.
- XMX GEMM via `gemm_convrot_int8_bf16_out` / `gemm_int8_bf16_out` with identity scales, or direct bf16 joint_matrix GEMM on B70.
- x_embedder: `[num_patches, 24]` → `[num_patches, dim]`.
- proj_out: `[num_patches, dim]` → `[num_patches, Cout×pt×p×p]`.
- AttNProjection (audio encode): `[B, D, Ta]` → `[B, C, Ta]`.

### 4.4 attention (video VAE decoder ViT3D)

Q `[Sq, H, D]`, K `[Sk, H, D]`, V `[Sk, H, D]` → out `[Sq, H, D]`.
- **Batched over heads**: each head is an independent attention; no cross-head communication.
- XMX `attention_bf16` with SLM-staged K/V tiles, online softmax, bf16 RNE output.
- Causal mask for decoder; sliding-window option for long context (item 30).
- **Explicit stride descriptors**: pass `ldq = D`, `ldk = D`, `ldv = D`, `ldo = D` explicitly to avoid oneDNN stride guesswork (Phase 15 known risk — keep fallback).
- Work-items capped at 98,304 by chunking Sq; grid = H heads × ceil(Sq / chunk).
- Scale = 1/sqrt(D) applied to QK logits.

### 4.5 SwiGLU FFN

`h = silu(x@w1+b1) * (x@w2+b2) → @w3+b3`, residual add.
- gate/up GEMM via XMX → swiglu_gated_residual epilogue → down_proj GEMM.
- Fused epilogue in a single kernel launch where possible.
- w3 is the FFN output projection `[dim, ffn_inner]` — **separate from attention out_w** `[dim, dim]` (xpu-av-vd audit fix applied).

### 4.6 RVQ quantizer (audio VAE encode)

Per-(b, q, t): find nearest codebook entry via bf16 distance, f32 accumulation.
- Batched over `B × num_quantizers × Ta`, one work-item per triplet.
- Capped at 98,304 work-items per launch; chunk if larger.
- Output: int32 codes + bf16 dequantized latent.

### 4.7 AttNProjection (audio VAE encode)

`[B, D, Ta]` × `[C, D]^T` → `[B, C, Ta]`.
- Linear GEMM via XMX or scalar fallback.
- bf16 storage, f32 accumulation, bf16 RNE output.

---

## 5. Spark-H3 / xuan Alignment

xuan fixed-block Spark/Sol (item 19 / xpu-sparse-attn) is orthogonal: this module accelerates the **dense VAE encode/decode** kernels that feed the DiT. Sparse attention (item 19) operates at the DiT layer, not the VAE. No conflict; both can be enabled simultaneously.

---

## 6. Performance Model

### 6.1 Video VAE decode (S=37,740, D=128, H=32, bf16)

Dense attention FLOPs/layer ≈ 2·S²·D·H ≈ 11.6 TFLOPs. XMX joint_matrix target utilisation 60–90 TOPS:
- compute ≈ 11.6 TFLOPs / 75 TOPS ≈ 155 ms
- memory traffic: Q/K/V ≈ 3 × S × D × H × 2 bytes ≈ 3 × 37740 × 128 × 32 × 2 ≈ 583 MB; at 600–900 GB/s ≈ 0.6–1.0 ms (bounded by weight streaming, tiled in SLM)
- kernel launch overhead: ~1 launch/layer (vs ~33k per-block sidecars in Phase 15) → negligible

Estimated total: **~50–150 ms/layer** vs Phase 15 ~366 s / 50 layers ≈ 7.3 s/layer → **~50–100× speedup** on the attention portion. End-to-end decode target: **≤ 60 s for 39f** (vs 366 s Phase 15), **≤ 8 min for 124f** (vs 2988 s).

### 6.2 Audio VAE encode/decode

Channels = 32, small T → compute << video VAE. Bottleneck is RVQ codebook search (memory bound). Batched bf16 distance + SLM codebook tiling target **10–20×** vs FP32 scalar.

### 6.3 Acceptance (vs ComfyUI / torch bf16 gold, owner venv, read-only)

| Op | relL2 budget | max abs diff | Speedup target |
|----|-------------|-------------|----------------|
| conv3d | ≤ 3e-3 | ≤ 2e-3 | ≥ 10× vs scalar |
| conv1d/transpose | ≤ 3e-3 | ≤ 2e-3 | ≥ 10× vs scalar |
| linear | ≤ 3e-3 | ≤ 2e-3 | ≥ 20× vs scalar |
| attention | ≤ 3e-3 | ≤ 2e-3 | ≥ 30× vs scalar flash |
| SwiGLU FFN | ≤ 3e-3 | ≤ 2e-3 | ≥ 20× vs scalar |
| RVQ | exact int codes | N/A | ≥ 10× vs scalar |
| End-to-end decode 39f | — | — | ≤ 60 s (vs 366 s) |
| End-to-end decode 124f | — | — | ≤ 8 min (vs 2988 s) |

---

## 7. Precision Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| bf16 accumulation drift | relL2 vs gold | f32 accumulation on XMX dot (matches item 44); verify ≤ 3e-3 |
| f16 overflow/underflow | NaN / inf | Prefer bf16 (wider exponent); f16 only with loss scaling; verify isfinite |
| FP32↔bf16 cast overhead | Performance | Elementwise, ≤ 98,304 WI; overlap via event chaining |
| oneDNN stride descriptors | Wrong results | Explicit ldq/ldk/ldv/ldo; keep scalar fallback; parity test vs ref |
| Weight overcommit | OOM | Single pre-allocated buffer; check_memory_budget() before allocation |

---

## 8. Fallback Strategy

- `VaePerfOptXpu::conv3d_bf16()` / `conv1d_bf16()` / … return `false` when XMX unavailable → caller uses existing scalar SYCL kernels in `xpu-av-vd` / `xpu-video-vae-encode` / `xpu-audio-vae-encode` (bit-exact baseline preserved).
- `cfg.use_xmx_*` flags and `cfg.precision == FP32` disable individual fast paths.
- No existing `xpu/*` file is modified; this module is additive only.

---

## 9. Test Plan

### 9.1 Host unit tests (compile/run anywhere, no B70)

`tests/test_vae_perf_opt.cpp`:
1. `test_config()` — config validation, max_batch_items bounds, fast-path enable/disable.
2. `test_workspace_bytes()` — conv3d/attention/RVQ workspace bounds, alignment, invalid dims → 0.
3. `test_bf16_conversion()` — f32↔bf16 RNE, known values, relL2.
4. `test_ref_conv3d()` / `test_ref_conv1d()` — reference conv correctness vs hand-computed.
5. `test_ref_rvq()` — reference RVQ correctness vs hand-computed codes.
6. `test_fast_path_disabled()` — host stub returns false (fallback path).

### 9.2 B70 device tests (declared, skipped off-B70)

- Each fast-path op vs host reference: relL2 ≤ 1e-3 (small matrices).
- Kernel launch ≤ 98,304 work-items (SYCL profiler).
- Device pointers only; pinned staging for weights; no overcommit.
- End-to-end VAE decode vs ComfyUI gold: relL2 ≤ 3e-3, wall time targets above.
- FP32 vs bf16 vs f16 precision sweep; NaN/overflow check (isfinite).

### 9.3 Acceptance

- All host unit tests pass.
- Fast paths disabled → scalar fallback produces identical results (bit-exact within FP32 rounding).
- B70: conv3d/attention/SwiGLU meet relL2 ≤ 3e-3 and speedup targets.
- No regression on cfg=1.0 / audio-locked path (unrelated, but ensure no shared state).

---

## 10. Deliverables

| File | Purpose |
|------|---------|
| `include/vae_perf_opt.hpp` | Public API: VaePerfOptConfig, VaePerfOptXpu, reference declarations |
| `src/vae_perf_opt.cpp` | Implementation: XMX delegation, scalar fallback, references, bounds |
| `tests/test_vae_perf_opt.cpp` | Host unit tests (config, bounds, conversion, refs, fallback) |
| `CMakeLists.txt` | Host + optional SYCL build |
| `DESIGN.md` | This file |
| `BUILD.md` | Build instructions (host + B70 SYCL) |
| `BENCHMARK.md` | Benchmark plan & acceptance |
| `README.md` | Module summary |

---

## 11. B70 Verification Runbook

```bash
cd xpu-vae-perf-opt
source /opt/intel/oneapi/setvars.sh

# Host test (no GPU)
g++ -std=c++20 -Wall -Wextra -O2 -I include \
  src/vae_perf_opt.cpp tests/test_vae_perf_opt.cpp -o test_vae_perf_opt
./test_vae_perf_opt

# SYCL device build (B70 only)
icpx -fsycl -O3 -std=c++20 -I include \
  src/vae_perf_opt.cpp -o libxpu_vae_perf_opt
```

驗證重點：
1. Host test 通過（config、workspace bounds、bf16 轉換、ref conv/RVQ 正確性、fast-path disabled fallback）
2. B70：實作 XMX joint_matrix conv3d/conv1d/attention；確認 scalar fallback 結果相同
3. 39f video VAE decode wall time ≤ 60 s (vs Phase 15 366 s); relL2 vs gold ≤ 3e-3
4. 124f video VAE decode wall time ≤ 8 min (vs Phase 15 2988 s)
5. audio encode RVQ / AttNProjection ≤ 10× vs scalar FP32
6. 單 kernel ≤ 98,304 work-item；workspace bounds 不誤觸；無 NaN/overflow

---

## 12. Attribution

Original code, Apache-2.0, derivative of xuan's VAE designs
(https://github.com/yixuzang01-design/xuan) and public Intel oneAPI/oneDNN/XMX
programming guidance. Public information only; no ComfyUI code copied; no
private files/keys/personal data.
