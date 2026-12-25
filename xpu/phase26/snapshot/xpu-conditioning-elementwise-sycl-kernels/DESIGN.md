# DESIGN — xuan-XPU Conditioning + Elementwise SYCL Device Kernels

Intel Arc Pro B70 (Xe-LP+, XMX BF16/INT8 dot pipes) + oneAPI DPC++ 2026.2 /
oneDNN 2026.1 / SYCL device kernel implementations for:

- **Conditioning** (extends item 40 xpu-conditioning host driver): TimeEmbedder,
  ConditionProj (bf16 GEMM + f32 fused bias + bf16 RNE), TokenRefiner (torch bf16
  semantics), video/audio PatchEmbed, AdaLN pruned GEMV, RMSNorm+mod, QK RMSNorm
  + RoPE.
- **Elementwise** (extends item 44 xpu-elementwise host driver): RMSNorm, QK
  RMSNorm+RoPE, SwiGLU, residual/gated residual, bf16 GEMM (f32 acc + f32 bias +
  bf16 RNE).

Original code, Apache-2.0, derivative of xuan src/models/h3/h3_modules.*,
h3_adaln_precompute.*, h3_block.cpp, src/codecs/qwen3vl/qwen3vl_cpu_ref.py, and
public Intel oneAPI/oneDNN/SYCL programming guidance. Extends items 40/44 host
drivers/prototypes with complete SYCL device kernels + host wrappers.

PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. SYCL device code
written for `icpx -fsycl` on B70; host wrappers compile standalone with any C++20
compiler (treat device pointers as host-accessible for validation). Label:
"not compiled here".

Safety rules honoured: kernels see device pointers only; weights copied once via
pinned staging; single kernel launch ≤ 98,304 work-items; no weight overcommit;
independent module (`xpu-conditioning-elementwise-sycl-kernels/` only); existing
`xpu/` paths untouched; scalar item 40/44 fallback retained.

---

## 1. Performance Context

From prior handoffs: conditioning and elementwise ops are the per-sample /
per-layer preprocessing and normalization ops that feed the DiT backbone. They
must be exact-bf16 aligned to torch/ComfyUI gold so chaotic conditioning does not
amplify rounding error. Current host C++20 prototypes (items 40/44) are
correctness-first scalar; this item provides SYCL device kernels for B70
acceleration using XMX joint_matrix / oneDNN where beneficial, scalar SYCL
fallback for correctness-critical paths.

Accuracy target (vs ComfyUI/torch bf16 gold): relL2 ≤ 3e-3 for conditioning
modules, ≤ 2e-4 for elementwise ops (matches items 40/44 budgets).

Performance target (B70, vs scalar host): conditioning GEMMs (ConditionProj,
PatchEmbed, AdaLN GEMV) ≥ 10× speedup via XMX/oneDNN BF16 GEMM with FP32
accumulation; elementwise ops (RMSNorm/RoPE/SwiGLU/residual) are memory-bound,
target ≥ 5× via SLM caching and vectorized loads.

---

## 2. Module Architecture

Two independent kernel sets, each with a host wrapper class:

| Kernel set | File | Host wrapper | Device kernels |
|------------|------|-------------|----------------|
| Conditioning | `src/kernels/conditioning_kernels.cpp` | `ConditioningModuleXpu` (item 40) | condition_proj, token_refiner, patch embed, AdaLN GEMV, RMSNorm+mod, QK RoPE, TimeEmbedder |
| Elementwise | `src/kernels/elementwise_kernels.cpp` | `ElementwiseXpu` (item 44) | RMSNorm, QK RoPE, SwiGLU, residual/gated residual, bf16 GEMM |

Common helpers (`src/kernels/xpu_common.cpp`):
- `bf16_rne` (round-to-nearest-even, matches items 40/44)
- `bf16_bits_to_f32`, `f32_to_bf16_bits`
- FP32 GEMM (row-major, k-order contiguous, f32 fused bias)
- RMSNorm, SwiGLU, RoPE scalar references

Work-item chunking via `rows_per_launch(n)` (cap 98,304) from items 40/44.

---

## 3. Conditioning Kernels

### 3.1 ConditionProj (bf16 GEMM + f32 fused bias + bf16 RNE)

```
out[L, hidden] = bf16_rne( text_in[L, text_dim] @ W[hidden, text_dim]^T + bias[hidden] )
```
- Upcast bf16 → f32, FP32 accumulation (k-order contiguous), f32 fused bias,
  single bf16 RNE output cast (gold condition_proj detail).
- XMX `joint_matrix` BF16 dot or oneDNN BF16 matmul with FP32 accumulation.
- Chunk L rows to ≤ 98,304 work-items.

### 3.2 TokenRefiner (torch bf16 semantics)

Per layer: RMSNorm → QKV → QK RMSNorm (no RoPE) → exact FP32-softmax dense
attention (L ≤ ~1024) → out proj + residual → RMSNorm → FC1 → SwiGLU → FC2 +
residual → final RMSNorm. All bf16 linear ops use FP32 accumulation + single
bf16 RNE cast. Dense attention computed in FP32 with online softmax.

### 3.3 Patch Embed / Patch Proj

Video: patchify [1,24,T,H,W] → patches [n_tok, 96] → linear_f32 → bf16 RNE per
row. Audio: pack → [2*Ta, 32] → linear_f32 → bf16 RNE per row. F32 GEMM with
FP32 accumulation + fused bias + bf16 RNE cast.

### 3.4 AdaLN Pruned GEMV

```
out[M, out] = bf16_rne( t_emb_f32[M, in] @ W[out, in]^T + bias[out] )
```
Gold detail: f32 t_emb × bf16-rounded f16 weights. Upcast weights to f32, FP32
accumulation, f32 fused bias, single bf16 RNE cast. Then 6-way BF16 split.

### 3.5 RMSNorm+mod (FinalLayer modulate)

```
h_f32[r,c] = bf16_rmsnorm(x[r]) * (1 + bf16_scale[mod_row]) + bf16_shift[mod_row]
```
FP32 RMSNorm, exact BF16 intermediate rounding (bf16_rmsnorm result rounded to
bf16), then f32 multiply-add, output f32.

### 3.6 QK RMSNorm + RoPE

Per head, in-place on packed QKV [S, 3·H·D]:
1. RMSNorm over D (FP32), bf16 RNE.
2. Split-half RoPE on [0, rot_dim): x0·c − x1·s, x0·s + x1·c in FP32, bf16 RNE
   per product (matches comfy_kitchen rms_rope_split_half_).
3. [rot_dim, D) passes through RMSNorm only.

### 3.7 TimeEmbedder

FP32 sinusoid + 2 linear layers + SiLU, f32 fused bias, bf16 RNE output.

---

## 4. Elementwise Kernels

### 4.1 RMSNorm

```
y = bf16_rne( x * rsqrt(mean(x^2) + eps) * w ), f32 accumulation
```

### 4.2 QK RMSNorm + RoPE (in-place on packed qkv[S, 3·H·D])

Same as conditioning §3.6.

### 4.3 SwiGLU

```
out = bf16_rne( silu(gate) * up ), f32 silu, f32 mul, single bf16 RNE cast
```

### 4.4 Residual / Gated Residual

```
out = bf16_rne( x + delta )          (plain)
out = bf16_rne( x + gate * value )   (gated, AdaLN gate)
```

### 4.5 bf16 GEMM

```
C[m,n] = bf16_rne( sum_k A[m,k]*B[n,k] + bias[n] ), FP32 K-order accumulation
```

---

## 5. Public API (headers)

### `include/conditioning_kernels.hpp`

```cpp
struct ConditioningConfig { ... };  // from item 40, reused
struct ConditioningWeights { ... }; // from item 40, reused

class ConditioningKernels {
public:
    bool condition_proj(queue& q, const __hip_bfloat16* text_in, int32_t L,
                        __hip_bfloat16* out, std::string* err = nullptr);
    bool token_refiner(queue& q, const __hip_bfloat16* text, int32_t L,
                       __hip_bfloat16* out, std::string* err = nullptr);
    bool video_patch_embed(queue& q, const float* video, int32_t T,H,W,
                           __hip_bfloat16* out, std::string* err = nullptr);
    bool audio_patch_embed(queue& q, const float* audio, int32_t Ta,
                           __hip_bfloat16* out, std::string* err = nullptr);
    bool qk_rmsnorm_rope(queue& q, __hip_bfloat16* qkv, int32_t S,H,D,rot_dim,
                         const float* cos, const float* sin, float eps,
                         std::string* err = nullptr);
    bool rmsnorm_mod(queue& q, const __hip_bfloat16* x, const __hip_bfloat16* norm_w,
                     const __hip_bfloat16* adaln, float* out_mod_f32,
                     int32_t seg_start,seg_len,mod_row,hidden,eps,
                     std::string* err = nullptr);
    bool adaln_pruned_gemv(queue& q, const float* t_emb, int32_t M, int32_t in_dim,
                           const void* weight, DType w_dt, const void* bias,
                           DType b_dt, __hip_bfloat16* out, int32_t out_features,
                           std::string* err = nullptr);
    bool time_embedder(queue& q, const float* t, int32_t M,
                       __hip_bfloat16* out, std::string* err = nullptr);
};
```

### `include/elementwise_kernels.hpp`

```cpp
struct ElemConfig { ... };  // from item 44, reused

class ElementwiseKernels {
public:
    bool rmsnorm_bf16(queue& q, const __hip_bfloat16* x, const __hip_bfloat16* w,
                      __hip_bfloat16* y, int32_t rows, int32_t dims, float eps,
                      std::string* err = nullptr);
    bool qk_rmsnorm_rope(queue& q, __hip_bfloat16* qkv, int32_t S,H,D,rot_dim,
                         const float* cos, const float* sin, float eps,
                         std::string* err = nullptr);
    bool swiglu_bf16(queue& q, const __hip_bfloat16* gate, const __hip_bfloat16* up,
                     __hip_bfloat16* out, int32_t rows, int32_t ffn,
                     std::string* err = nullptr);
    bool residual_add_bf16(queue& q, const __hip_bfloat16* x,
                           const __hip_bfloat16* delta, __hip_bfloat16* out,
                           int64_t n, std::string* err = nullptr);
    bool gated_residual_bf16(queue& q, const __hip_bfloat16* x,
                             const __hip_bfloat16* gate,
                             const __hip_bfloat16* value, __hip_bfloat16* out,
                             int64_t n, std::string* err = nullptr);
    bool gemm_bf16_f32acc_bias_bf16out(queue& q, const __hip_bfloat16* A,
                                       const __hip_bfloat16* W, const float* bias,
                                       __hip_bfloat16* C, int32_t M,N,K,
                                       std::string* err = nullptr);
};
```

---

## 6. Integration with items 40/44

These SYCL kernels replace the stub bodies in item 40's `src/conditioning_xpu.cpp`
and item 44's `src/elementwise_xpu.cpp`. The host wrapper classes
(`ConditioningModuleXpu`, `ElementwiseXpu`) from items 40/44 delegate to these
kernels.

Integration flow (per denoise step, conditioning runs once per sample before DiT
blocks):
```
1. TimeEmbedder(t) → t_emb_bf16
2. ConditionProj(text_in) → cond_bf16  (f32 fused bias → bf16 RNE)
3. TokenRefiner(cond_bf16) → text_out_bf16  (torch bf16)
4. Video/Audio PatchEmbed → patch tokens_bf16  (bf16 linear)
5. RoPE cos/sin from position_ids (f32)
6. AdaLN precompute → 6× mod tables per layer
7. Per DiT block: RMSNorm+mod → qkv_rope → attn → MLP
```

Do not modify existing `xpu/` paths; item 40/44 host drivers remain the entry
point, delegating to these kernels.

---

## 7. Accuracy / Perf / Risk

Accuracy targets (vs ComfyUI/torch bf16 gold):
- ConditionProj / PatchEmbed / AdaLN GEMV: relL2 ≤ 3e-3.
- TokenRefiner: relL2 ≤ 2e-3 per layer.
- QK RMSNorm+RoPE: max abs diff ≤ 2e-3.
- Elementwise RMSNorm/SwiGLU/residual/GEMM: relL2 ≤ 1e-3 / max abs diff ≤ 2e-4.

Performance targets (B70, vs scalar host):
- Conditioning GEMMs: ≥ 10× speedup (XMX/oneDNN BF16 GEMM).
- Elementwise ops: ≥ 5× speedup (SLM caching, vectorized loads).

Risks:
1. **XMX joint_matrix API stability** — verify intrinsics on B70; scalar SYCL
   fallback provided.
2. **bf16 accumulation drift** — FP32 accumulation matches items 40/44; verify
   relL2 ≤ 3e-3.
3. **RoPE split-half ordering** — must match `rms_rope_split_half_` exactly.
4. **No compiler here** — all device code untested on B70.

---

## 8. Test Plan

Host unit tests (compile/run anywhere, no B70):
- `bf16_rne` ties-to-even.
- ConditionProj vs CPU reference (relL2 ≤ 1e-3).
- RMSNorm vs CPU reference (relL2 ≤ 1e-3).
- QK RMSNorm+RoPE vs item 40 reference (max abs diff ≤ 2e-3).
- SwiGLU vs f32 reference (relL2 ≤ 1e-3).
- Residual/gated residual vs f32 (max abs diff ≤ 2e-4).
- GEMM vs reference (relL2 ≤ 1e-3).

B70 device tests (declared, skipped off-B70):
- Each kernel ≤ 98,304 work-items.
- Device pointers only; single weight copy; no overcommit.
- Conditioning vs ComfyUI gold (relL2 ≤ 3e-3).
- Elementwise vs torch gold (relL2 ≤ 1e-3).

Acceptance: all host unit tests pass; B70 device tests meet budgets.

---

## 9. Deliverables

1. `DESIGN.md` (this file)
2. `include/sycl_compat.hpp`, `include/bf16_rne.hpp`
3. `include/conditioning_kernels.hpp`, `include/elementwise_kernels.hpp`
4. `src/kernels/conditioning_kernels.cpp`
5. `src/kernels/elementwise_kernels.cpp`
6. `src/kernels/xpu_common.cpp` (+ header)
7. `tests/test_conditioning_elementwise_kernels.cpp`
8. `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md` / `README.md`
