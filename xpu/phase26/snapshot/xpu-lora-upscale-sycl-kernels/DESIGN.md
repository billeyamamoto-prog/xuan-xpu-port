# DESIGN — xuan-XPU LoRA Fold + Stage C 3D Latent Upscaler SYCL Device Kernels

Intel Arc Pro B70 (Xe-LP+, XMX BF16/INT8 dot pipes) + oneAPI DPC++ 2026.2 /
oneDNN 2026.1 / SYCL device kernel implementations for:

- **LoRA / Turbo 4-step fold**: dequant INT8 ConvRot W → FP32 → inverse-Hadamard
  (unrotate) → add (alpha/rank)·(B@A) LoRA delta → Hadamard ConvRot (re-rotate)
  → quant → pack btiled INT8, all in-place on GPU. Multi-LoRA: dequant once,
  accumulate all deltas in FP32, requant once. strength == 0 short-circuits.
- **Stage C 3D latent upscaler**: denorm → patch embed → per-block
  (GroupNorm(32)+SiLU + 3D conv (L3-tiled im2col+GEMM) + emb_proj + residual)
  + temporal conv (depthwise+pointwise) → post norm → conv_out → pixel_shuffle_2x
  → renorm → output. Slab-based (slab_frames=16, halo) temporal processing with
  slab-edge dedup.

Original code, Apache-2.0, derivative of xuan src/models/h3/h3_lora_fold.* and
src/codecs/upscaler_3d/*. Extends item 37 (xpu-lora-upscale host driver/design)
with complete SYCL device kernels + host wrappers.

PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. SYCL device code
written for `icpx -fsycl` on B70; host wrappers compile standalone with any C++20
compiler (treat device pointers as host-accessible for validation). Label:
"not compiled here".

Safety rules honoured: kernels see device pointers only; weights copied once via
pinned staging; single kernel launch ≤ 98,304 work-items; no weight overcommit;
independent module (`xpu-lora-upscale-sycl-kernels/` only); existing `xpu/`
paths untouched; scalar item 37 fallback retained.

---

## 1. Performance Context

From the handoff: on B70, current scalar bf16 flash attention is 120–150× slower
than omni f16 sidecar; TE/VAE also need acceleration. LoRA fold and Stage C are
the two heaviest non-attention stages:

- **LoRA fold**: runs once per LoRA switch (not every step). 200 matrices
  (50 layers × 4 projections), rank 8–64. Dominated by INT8 dequant + Hadamard
  + FP32 GEMM (B@A) + re-quant. Target: fold 200 matrices in ~1–3 s, amortized
  across steps (strength==0 → 0 ms).
- **Stage C**: runs once per two-pass (B1 → C → B2). 124f 1088p latent
  [1,24,31,68,120] → [1,24,31,192,108] (2× spatial). Dominated by 3D conv
  (im2col+GEMM) across slabs. Target: Stage C VRAM < 8 GiB, ~2–5 s/clip.

Both are memory-bandwidth-bound on scalar code; XMX joint_matrix / oneDNN GEMM
with L3 tiling and SLM staging is the key optimization. Correctness-first scalar
SYCL is provided first; hot spots flagged for XMX/oneDNN optimization.

---

## 2. Module Architecture

Two independent kernel sets, each with a host wrapper class:

| Kernel set | File | Host wrapper | Device kernels |
|------------|------|-------------|----------------|
| LoRA fold | `src/kernels/lora_fold_kernels.cpp` | `LoRAFolderXpu::fold_inplace` | dequant, unrotate, GEMM delta, re-rotate, quant, pack |
| Stage C | `src/kernels/upscaler_3d_kernels.cpp` | `LatentUpscaler3DXpu::upscale_gpu` | denorm, patch embed, GN+SiLU, 3D conv, emb_proj, residual, temporal conv, post norm, conv_out, pixel_shuffle_2x, renorm |

Common helpers (`src/kernels/xpu_common.cpp`):
- `bf16_rne` (round-to-nearest-even, matches item 44)
- `bf16_bits_to_f32`, `f32_to_bf16_bits`
- Hadamard ConvRot (group 64/256) forward/inverse
- INT8 quant/dequant with per-row scale
- FP32 GEMM (row-major, k-order contiguous, f32 fused bias)

Work-item chunking via `rows_per_launch(n)` (cap 98,304) from item 44.

---

## 3. LoRA Fold Kernels

### 3.1 Data flow (per target matrix W [N, K], INT8 ConvRot)

```
INT8 stored [N,K] (btiled, per-row scale[n], already Hadamard-rotated)
   │ dequant: W_rot[n,k] = int8[n,k] * scale[n]     (FP32, rotated domain)
   ▼
inverse Hadamard ConvRot per group G (G=64 or 256): W_orig = T(W_rot) / sqrt(G)
   │ T = normalized Hadamard (self-inverse, T·T = I)
   ▼
W_orig' = W_orig + (alpha/rank) * (B @ A)          (FP32 GEMM, B[N,rank], A[rank,K])
   ▼
Hadamard ConvRot: W_rot' = T(W_orig') / sqrt(G)     (FP32, rotated domain)
   │ equivalently: W_rot' = W_rot + T(delta)/sqrt(G)
   ▼
quant: per-row amax scale, int8 = clamp(round(W_rot' / scale'), -127, 127)
   ▼
pack btiled INT8 (tiled_weight_i8_bytes)            (device, in-place)
```

Key simplification: since T is self-inverse (T·T = I), `stored' = stored + T(delta)/sqrt(G)`.
We implement the explicit unrotate → add → re-rotate for clarity matching xuan.

### 3.2 Kernels

**`launch_dequant_int8_rot`**: `[N,K]` grid. Each work-item dequants one element:
`W_rot[n,k] = int8_w[n,k] * scale[n]`. Output FP32 [N,K].

**`launch_hadamard_convrot_f32`**: `[N, ceil(K/G)]` grid. Each work-item applies
normalized Hadamard to one group of G elements in a row. In-place FP32.

**`launch_gemm_delta_bf16`**: `[N, ceil(K/tile)]` grid. Computes `delta[n,k] =
(alpha/rank) * sum_r B[n,r] * A[r,k]` using private FP32 accumulator, k-order
contiguous. Output FP32 [N,K]. Chunk N to ≤ 98,304 work-items.

**`launch_add_delta_inplace`**: `[N,K]` grid. `W_orig' = W_orig + delta`. In-place FP32.

**`launch_quant_pack_int8`**: `[N, ceil(K/tile)]` grid. Per-row amax scale,
quantize to INT8, pack btiled tiled_weight_i8_bytes. Output INT8 [N,K] (in-place,
overwrites input). Chunk N to ≤ 98,304 work-items.

**`launch_fold_target_inplace`** (orchestrator kernel): calls the above in
sequence for one target matrix. Host launches one orchestrator per target, or a
single kernel with grid over targets. Chunk targets to ≤ 98,304 work-items.

### 3.3 Multi-LoRA

Dequant once per target, accumulate all deltas in FP32 accumulator, requant once.
`fold_inplace` loops over LoRAs: for each, compute delta, `W_orig_acc += delta`;
after all LoRAs, single re-rotate + quant + pack.

### 3.4 Host wrapper `LoRAFolderXpu::fold_inplace`

- Validates probed targets, strength > 0.
- Allocates FP32 scratch [N,K] per target (from VmmPool or temporary).
- Launches kernel sequence per target on `queue`.
- strength == 0 → return immediately (0 ms).
- Pinned staging: weights already on device (staged at load); no re-upload.

---

## 4. Stage C 3D Latent Upscaler Kernels

### 4.1 Data flow

```
input latent [B, 24, T, H, W] (FP32, ncthw)
   │ denorm: x = (x - latents_mean) / latents_std
   ▼
patch embed (pt=1, ph=2, pw=2): [B, 24, T, H/2, W/2] → tokens [n_tok, 96]
   │ linear_f32 [n_tok, 96] @ W[5376, 96] + b → [n_tok, 5376]
   ▼
per block (N blocks):
   GroupNorm(32) + SiLU
   3D conv (L3-tiled im2col + GEMM) [n_tok, 5376] → [n_tok, 5376]
   emb_proj: t_emb [5376] → [n_tok, 5376] (broadcast add)
   residual: x = x + out
   ▼
temporal conv (depthwise 3×1×1 + pointwise 1×1×1) over T dim
   ▼
post norm → conv_out [n_tok, 96] → pixels [B, 24, T, H_pad, W_pad]
   │ pixel_shuffle_2x: [B, 24, T, H/2, W/2] → [B, 24, T, H, W] (2× spatial)
   ▼
renorm: x = x * latents_std + latents_mean
   ▼
output slab (dedup halo)
```

### 4.2 Slab processing

- `slab_frames = 16`, `halo` (e.g. 2 for 3D conv kt=3 → halo=1 per side, but
  use 2 for safety).
- For each slab [t0, t1): input range [a, b) = [max(t0-halo,0), min(t1+halo,T)).
- Process slab, write output [t0, t1), dedup halo (only write [t0, t1) once).
- Last slab may be shorter.

### 4.3 Kernels

**`launch_denorm`**: `[B*T*H*W]` grid. `x = (x - mean[c]) / std[c]`. Chunk to ≤ 98,304.

**`launch_patch_embed`**: `[n_tok]` grid per batch. im2col patches [96] then
`linear_f32` [n_tok, 96] @ W[5376, 96] + b → [n_tok, 5376] FP32. Chunk n_tok.

**`launch_groupnorm_silu`**: `[n_tok]` grid. GN(32) over channels, then SiLU.
FP32, in-place.

**`launch_conv3d_3d`**: L3-tiled im2col + GEMM. `[n_tok_chunks]` grid. Each
work-item computes one output token's dot product over im2col column. FP32 acc.
Chunk to ≤ 98,304.

**`launch_emb_proj_residual`**: `[n_tok]` grid. `x = x + t_emb_proj` (broadcast).
FP32, in-place.

**`launch_temporal_conv`**: `[T*H*W]` grid per batch/channel. Depthwise 3×1×1
then pointwise 1×1×1. FP32.

**`launch_post_norm_conv_out`**: `[n_tok]` grid. Norm then linear to [96].

**`launch_pixel_shuffle_2x`**: `[T*H_out*W_out]` grid. Rearrange
[B, 24, T, H/2, W/2] → [B, 24, T, H, W]. FP32.

**`launch_renorm`**: `[B*T*H*W]` grid. `x = x * std[c] + mean[c]`.

**`launch_upscale_slab`** (orchestrator): sequences the above per slab.

### 4.4 Host wrapper `LatentUpscaler3DXpu::upscale_gpu`

- Validates staged state.
- Computes slabs via `plan_temporal_slabs` (item 37).
- Per slab: launch kernel sequence, dedup halo on write.
- FP32 scratch for intermediate activations (from VmmPool).
- Pinned staging: weights staged once at load.

---

## 5. Common Helpers

**bf16 RNE** (item 44 semantics):
```
bf16_rne(v): u = bits(v); if NaN → canonical; u += 0x7FFF + ((u>>16)&1);
             return bits(u>>16)
```

**Hadamard ConvRot** (group G=64 or 256, scale 1/√G):
- Forward: in-place Hadamard butterfly on groups of G, then multiply by 1/√G.
- Inverse: same (self-orthogonal).

**INT8 quant/dequant** (per-row scale):
- dequant: `f32 = int8 * scale`
- quant: `amax = max|x|`, `scale = amax/127`, `int8 = clamp(round(x/scale), -127, 127)`

**FP32 GEMM** (row-major, k-order contiguous, f32 fused bias):
```
C[m,n] = bf16_rne( sum_k A[m,k]*B[n,k] + bias[n] )
```

---

## 6. Public API (headers)

### `include/lora_fold_kernels.hpp`

```cpp
struct LoRAFoldConfig { ... };  // from item 37, reused
struct LoRALinearTarget { ... }; // from item 37, reused

class LoRAFolderKernels {
public:
    bool fold_target_inplace(queue& q, const LoRALinearTarget& tgt,
                             float strength, const __hip_bfloat16* lora_A,
                             const __hip_bfloat16* lora_B, int32_t rank,
                             float alpha, std::string* err = nullptr);
    bool fold_multi_lora_inplace(queue& q,
                                 const std::vector<LoRALinearTarget>& targets,
                                 const std::vector<LoRASpec>& loras,
                                 std::string* err = nullptr);
private:
    // device kernel launchers
    ...
};
```

### `include/upscaler_3d_kernels.hpp`

```cpp
struct Upscaler3DConfig { ... };  // from item 37, reused

class Upscaler3DKernels {
public:
    bool upscale_slab(queue& q, const float* input, float* output,
                      int32_t B, int32_t T, int32_t H, int32_t W,
                      int32_t t0, int32_t t1, int32_t a, int32_t b,
                      int32_t halo, const Upscaler3DConfig& cfg,
                      float* scratch_fp32, size_t scratch_elems,
                      std::string* err = nullptr);
private:
    ...
};
```

---

## 7. Integration with item 37 (xpu-lora-upscale)

These kernels replace the stub bodies in item 37's `src/lora_fold_xpu.cpp` and
`src/upscaler_3d_xpu.cpp`. The host wrapper classes (`LoRAFolderXpu`,
`LatentUpscaler3DXpu`) from item 37 delegate to these kernels.

Integration flow (per denoise step / pass):
```
1. LoRA fold (once per LoRA switch, before B1):
   LoRAFolderKernels::fold_multi_lora_inplace(q, targets, loras, &err)
2. Stage C (once per two-pass, B1 → C → B2):
   for each slab: Upscaler3DKernels::upscale_slab(q, ...)
```

Do not modify existing `xpu/` paths; item 37's host driver remains the entry
point, delegating to these kernels.

---

## 8. Accuracy / Perf / Risk

Accuracy targets (vs ComfyUI/torch bf16 gold):
- LoRA fold: relL2 ≤ 3e-3 per layer vs gold folded weight.
- Stage C: relL2 ≤ 3e-3 per clip vs ComfyUI latent upscaler gold.
- Slab edges: no visible seam (dedup verified).

Performance targets (B70, vs scalar item 37):
- LoRA fold 200 matrices: ~1–3 s (once, amortized).
- Stage C 124f 1088p: ~2–5 s/clip, VRAM < 8 GiB.

Risks:
1. **XMX joint_matrix API** — verify intrinsics on B70; scalar SYCL fallback
   provided.
2. **Hadamard ConvRot correctness** — verify against item 40 CPU ref
   `hadamard_convrot_inplace`.
3. **Slab halo dedup** — verify no seam at slab boundaries.
4. **No compiler here** — all device code untested on B70.

---

## 9. Test Plan

Host unit tests (compile/run anywhere, no B70):
- `bf16_rne` ties-to-even.
- Hadamard ConvRot forward/inverse round-trip (identity).
- INT8 quant/dequant round-trip.
- FP32 GEMM vs reference (relL2 ≤ 1e-3).
- LoRA fold end-to-end vs CPU reference (relL2 ≤ 3e-3).
- Stage C slab dedup (no seam).
- conv3d vs reference (relL2 ≤ 3e-3).

B70 device tests (declared, skipped off-B70):
- Each kernel ≤ 98,304 work-items.
- Device pointers only; single weight copy; no overcommit.
- LoRA fold vs gold folded weight (relL2 ≤ 3e-3).
- Stage C vs ComfyUI gold (relL2 ≤ 3e-3, no seam).
- End-to-end two-pass 1088p 124f wall time.

Acceptance: all host unit tests pass; B70 device tests meet budgets.

---

## 10. Deliverables

1. `DESIGN.md` (this file)
2. `include/sycl_compat.hpp`, `include/bf16_rne.hpp`
3. `include/lora_fold_kernels.hpp`, `include/upscaler_3d_kernels.hpp`
4. `src/kernels/lora_fold_kernels.cpp`
5. `src/kernels/upscaler_3d_kernels.cpp`
6. `src/kernels/xpu_common.cpp` (+ header)
7. `tests/test_lora_upscale_kernels.cpp`
8. `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md` / `README.md`
