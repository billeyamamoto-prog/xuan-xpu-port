# DESIGN — xuan-XPU Exact-BF16 Conditioning Module + GEMM Rounding Strategy

MiniMax-H3 (xuan, Apache-2.0) conditioning ported to Intel Arc Pro B70 (oneAPI 2026.2 / oneDNN 2026.1 / SYCL).
Standalone conditioning module: text refiner / token refiner, condition_proj, patch embed/proj, AdaLN/mod,
RMSNorm+mod, qk-norm+RoPE — with exact-bf16 GEMM accumulation/rounding aligned to torch/ComfyUI bf16 semantics.

This is original code (Apache-2.0), derivative of xuan's conditioning design. Public information only.

PROTOTYPE: no DPC++ compiler / Arc B70 in this environment. Host C++20 reference implementations compile
standalone for validation; SYCL device kernels are structured for fill-in on B70 (BUILD.md). Label: "not compiled here".

Safety rules honoured: kernels see device pointers only; weights copied once via pinned staging; single kernel
launch ≤ 98,304 work-items; no weight overcommit; independent module — existing xpu/ files, dense/p10 and TE
fallback paths untouched.

---

## 1. Scope — Conditioning Module Components

Per xuan src/models/h3/h3_modules.* and src/codecs/qwen3vl/qwen3vl_cpu_ref.cpp, the conditioning path
(pre-DiT-block) consists of:

| # | Module | Input | Output | Precision | Rounding rule |
|---|--------|-------|--------|-----------|---------------|
| 1 | TimeEmbedder | t_f32 [M] | t_emb_bf16 [M, time_embed_dim] | F32 compute → BF16 | f32 fused bias → bf16 RNE at output cast |
| 2 | ConditionProj | text_in_bf16 [L, text_dim] | cond_bf16 [L, hidden] | BF16 linear | **f32 fused bias → bf16 RNE** (gold detail) |
| 3 | TokenRefiner | cond_bf16 [L, hidden] | text_out_bf16 [L, hidden] | torch bf16 | bf16 linear, f32 accum, bf16 RNE output |
| 4 | Video PatchEmbed | video_f32 [1,24,T,H,W] | tokens_bf16 [n_tok, hidden] | F32 linear | bf16 linear, target rows bf16-valued |
| 5 | Audio PatchEmbed | audio_f32 [1,32,2,Ta] | tokens_bf16 [2*Ta, hidden] | F32 linear | bf16 linear, target rows bf16-valued |
| 6 | AdaLN/mod | t_emb + adaln weights | 6× mod tables [shift|scale|gate] | f32 t_emb × bf16 weights | bf16-rounded f16 weights, f32 t_emb |
| 7 | RMSNorm + mod | x_bf16 + mod | mod_f32 [seg, hidden] | FP32 island | exact BF16 intermediate, then to f32 |
| 8 | QK RMSNorm + RoPE | qkv_bf16 [S, 3·H·D] | qkv_rope_bf16 | f32 compute | bf16 round at end (rms_rope_split_half_) |

The two gold rounding details that must be matched exactly:
- **condition_proj bias is f32 fused bias→bf16 cast**: bias added in FP32 after GEMM accumulation, then single bf16 RNE cast.
- **patch proj is bf16 linear (target rows bf16-valued)**: F32 input upcast, F32 GEMM with F32 bias, then bf16 RNE cast per row.

---

## 2. Exact-BF16 GEMM Accumulation / Rounding Strategy (Core)

This is the heart of the handoff. Every conditioning GEMM follows the same three-step rule:

### Step 1 — FP32 accumulation (never bf16 accumulation)

```
acc[m][n] = 0.0f   // FP32
for k in 0..K:
    acc[m][n] += float(A[m][k]) * float(B[n][k])   // FP32 multiply-add
```

All inputs (bf16/f16/f32) are upcast to FP32 before the dot product. Accumulation is strictly FP32,
in k-order (contiguous K inner loop), matching torch's bf16 matmul behaviour on XPU/CPU.

### Step 2 — f32 fused bias (added in FP32, before cast)

```
if bias != null:
    acc[m][n] += float(bias[n])   // FP32 fused bias add
```

This is the gold condition_proj detail: bias is **not** cast to bf16 before the add; it is added in FP32.

### Step 3 — bf16 RNE output cast (single cast at the end)

```
out[m][n] = float2bf16_rne(acc[m][n])   // round-to-nearest-even
```

Exactly one bf16 cast, at the GEMM output. No intermediate bf16 casts inside the accumulation loop.

#### `float2bf16_rne` (round-to-nearest-even, matching xuan `bf16_round_f32` / `rms_rope_split_half_`)

```cpp
uint16_t f32_to_bf16_rne(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if (((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u))
        return (u >> 16) | 0x0040u;   // NaN -> canonical bf16 NaN
    u += 0x7fffu + ((u >> 16) & 1u);  // RNE: add 0x7FFF + round bit
    return (u >> 16);
}
float bf16_rne(float v) { return bf16_bits_to_f32(f32_to_bf16_rne(v)); }
```

### Module-specific instantiations

| Module | A dtype | B dtype | bias dtype | C dtype | Notes |
|--------|---------|---------|------------|---------|-------|
| ConditionProj | bf16→f32 | bf16→f32 | bf16→f32 | bf16 | f32 fused bias → bf16 RNE |
| TokenRefiner linear | bf16→f32 | bf16→f32 | none/bf16→f32 | bf16 | torch bf16 semantics |
| PatchEmbed proj | f32 | f32 | f32 | bf16 | target rows bf16-valued |
| TimeEmbedder linear | f32 | f32 | f32 | f32→bf16 | f32 fused bias → bf16 |
| AdaLN GEMV | f32 (t_emb) | bf16→f32 (weights) | bf16→f32 | bf16 | f32 t_emb × bf16-rounded f16 weights |
| FinalLayer video_out | f32 (modulate) | f32 | f32 | f32 | FP32 island, no bf16 cast until unpatchify |

### Accumulation order note

K-loop is sequential in k (contiguous). For tile-based SYCL GEMM (Wave32/WMMA), each thread accumulates
a private FP32 accumulator over its k-tile, then a single tree reduction in FP32 before the bias add and
bf16 cast. This preserves torch-equivalent results within 1 ulp.

---

## 3. Module Designs

### 3.1 ConditionProj (condition_proj)

```
cond_bf16[L, hidden] = bf16_rne( text_in_bf16[L, text_dim] @ cond_w_bf16[hidden, text_dim]^T + cond_b_f32[hidden] )
```

- Weights: BF16 [hidden, text_dim] (e.g. [5376, 5120]), bias BF16 [hidden], both upcast to F32 in the kernel.
- Bias added in FP32 (f32 fused bias), single bf16 RNE cast at output.
- No intermediate bf16 cast.
- Work-items: L rows × 1 work-item each (or tiled). ≤ 98,304 work-items per launch by chunking L.

### 3.2 TokenRefiner / Text Refiner (refiner_blocks × N)

Per layer (bf16, torch semantics):
1. RMSNorm(x) → f32 compute, bf16 output
2. QKV linear (bf16, no bias) → f32 accum, bf16 out
3. Per-head QK RMSNorm (no RoPE) → f32, bf16 out
4. Exact FP32-softmax dense attention (L_txt ≤ ~1024) → bf16 out
5. Out proj linear + residual → bf16
6. RMSNorm → bf16
7. FC1 → SwiGLU → FC2 + residual → bf16
8. Final RMSNorm → bf16

Uses `linear_bf16` with f32 accumulation + bf16 RNE output cast. Matches ComfyUI text refiner (torch bf16).

### 3.3 Patch Embed / Patch Proj

Video: `video_f32[1,24,T,H,W]` → patchify (pt=1, ph=2, pw=2) → `patches_f32[n_tok, video_patch_dim]`
→ `linear_f32` (weight/bias F32) → `bf16_rne` cast → `tokens_bf16[n_tok, hidden]`.

Audio: `audio_f32[1,32,2,Ta]` → pack → `[ch·Ta, C]` → `linear_f32` → `bf16_rne` → `tokens_bf16[ch·Ta, hidden]`.

"Patch proj is bf16 linear (target rows bf16-valued)": each output row is a single bf16 RNE cast from the
FP32 GEMM result + F32 bias.

### 3.4 AdaLN / mod (6-way)

Unpruned path (per xuan h3_adaln_precompute.cpp):
1. `t_emb_bf16` → SiLU → ConvRot(G=64) → INT8 quant → Row-major INT8 GEMV → `adaln_raw_bf16[M, adaln_out]`
2. 6-way BF16 split into shift_msa/scale_msa/gate_msa/shift_mlp/scale_mlp/gate_mlp.

Pruned path (gold detail — "AdaLN GEMV is f32 t_emb×bf16-rounded f16 weights"):
1. `t_emb_f32[M, in_dim]` × `W_bf16[out, in]` (upcast bf16→f32) → f32 GEMV
2. `+ bias_f32[out]` (f32 fused bias)
3. `bf16_rne` cast → `adaln_raw_bf16[M, out]`
4. 6-way split.

The AdaLN precompute table is `[num_layers, 6, M_all·n_mod, hidden]` BF16, precomputed once per sample.

### 3.5 RMSNorm + mod (FinalLayer modulate)

```
h_f32[r, c] = float( bf16_rmsnorm(x[r]) · (1 + bf16_scale[mod_row]) + bf16_shift[mod_row] )
```

- RMSNorm in FP32 (rstd = 1/sqrt(mean(x²) + eps)), weight applied in FP32.
- The modulated value is computed with exact BF16 intermediate rounding (bf16_rmsnorm result rounded to bf16,
  then multiplied by (1+scale) in f32, plus shift in f32), then `.to(torch.float32)` — i.e. output is f32.
- Matches xuan `launch_final_modulate_to_f32`.

### 3.6 QK RMSNorm + RoPE (qk-norm+rope)

Per head, in-place on packed QKV [S, 3·H·D]:
1. RMSNorm over D dims: `rstd = 1/sqrt(mean(x²) + eps)` in FP32, `y = x · rstd · w` in FP32.
2. Split-half RoPE on first `rot_dim` dims: `x' = x·cos + permute(x)·sin` in FP32.
3. `bf16_rne` cast on every output element — matches `rms_rope_split_half_` bf16 rounding.
4. Dim range `[rot_dim, D)` passes through RMSNorm only (bf16 cast).

Non-RoPE variant (token refiner QK norm): steps 1 + 3 only, no RoPE.

---

## 4. Public API (include/conditioning_xpu.hpp)

All host-compilable C++20. SYCL queue/stream parameters are accepted but device kernels are stubs on this host;
fill in on B70 with oneAPI DPC++ 2026.2.

```
struct ConditioningConfig {
    int32_t hidden_size = 5376, text_dim = 5120, time_embed_dim = 2688;
    int32_t num_heads = 56, head_dim = 128, rot_dim = 96, ffn_size = 14336;
    int32_t refiner_layers = 2, refiner_inner = 0, refiner_ffn = 0;
    int32_t patch_t=1, patch_h=2, patch_w=2, video_channels=24, video_patch_dim=96;
    int32_t audio_channels=2, audio_patch_dim=32;
    int32_t adaln_in_dim=0, adaln_out_features=0, final_modalities=1;
    float norm_eps=1e-5f, qk_norm_eps=1e-5f, final_norm_eps=1e-5f;
    bool adaln_is_pruned = false;
};

struct ConditioningWeights {
    // ConditionProj (BF16)
    const __hip_bfloat16* cond_proj_w = nullptr;  // [hidden, text_dim]
    const __hip_bfloat16* cond_proj_b = nullptr;  // [hidden]
    // TokenRefiner layers
    std::vector<RefinerLayerWeights> refiner_layers;
    const __hip_bfloat16* refiner_final_norm_w = nullptr;
    // Patch projections (F32)
    const float* video_patch_w = nullptr; const float* video_patch_b = nullptr;
    const float* audio_patch_w = nullptr; const float* audio_patch_b = nullptr;
    // RoPE
    const float* rope_inv_freq = nullptr;
    // TimeEmbedder (F32)
    const float* te_in_w=nullptr,*te_in_b=nullptr,*te_out_w=nullptr,*te_out_b=nullptr;
    // AdaLN (pruned path)
    const void* adaln_w=nullptr; DType adaln_w_dt=BF16; const void* adaln_b=nullptr; DType adaln_b_dt=BF16;
    // FinalLayer
    const __hip_bfloat16* final_norm_w=nullptr;
    const float* final_video_w=nullptr,*final_video_b=nullptr;
    const float* final_audio_w=nullptr,*final_audio_b=nullptr;
};

class ConditioningModuleXpu {
public:
    bool load_weights(safetensors, config, arena, stream, err);
    bool forward_time_embedder(t_f32[M], M, out_t_emb_bf16[M, time_embed_dim], ...)  // F32→BF16
    bool forward_condition_proj(text_in_bf16[L, text_dim], L, out_bf16[L, hidden], ...)  // f32 fused bias→bf16
    bool forward_token_refiner(text_bf16[L, hidden], L, out_bf16[L, hidden], ...)  // torch bf16 refiner
    bool forward_video_patch_embed(video_f32[1,24,T,H,W], T,H,W, out_bf16[n_tok,hidden], ...)
    bool forward_audio_patch_embed(audio_f32[1,32,2,Ta], Ta, out_bf16[2*Ta,hidden], ...)
    bool forward_qk_rmsnorm_rope(qkv_bf16[S,3·H·D], S,H,D,rot_dim,cos,sin,eps, ...)
    bool forward_qk_rmsnorm_no_rope(qkv_bf16[S,3·H·D], S,H,D,qn_w,kn_w,eps, ...)
    bool forward_rmsnorm_mod(x_bf16, norm_w, adaln_shift/scale[mod_row], seg_start,seg_len,hidden,eps, out_f32)
    bool forward_adaln_pruned_gemv(t_emb_f32[M,in], M, W_bf16, bias, out_bf16[M,out], ...)
    bool forward_adaLN_split(adaln_raw_bf16[M,out], 6×mod_ptrs, M*n_mod, hidden, ...)
private:
    // bf16 RNE helpers, fp32 GEMM reference, workspace
};
```

bf16 RNE helpers (standalone, compile on any C++20 host):
```
uint16_t f32_to_bf16_rne(float v);
float    bf16_rne(float v);
float    bf16_bits_to_f32(uint16_t bits);
void     gemm_bf16_acc_f32_bias_bf16_out(const bf16* A, const bf16* W, const bf16* b, bf16* C, M,N,K);
void     gemm_f32_acc_f32_bias_bf16_out(const float* A, const float* W, const float* b, bf16* C, M,N,K);
void     rmsnorm_bf16(const bf16* x, const bf16* w, bf16* y, rows, cols, eps);
```

---

## 5. Integration with xuan-XPU Pipeline (item 33)

Per denoise step, conditioning runs once per sample (before DiT blocks):

```
1. prepare_av_noise_f32(seed, ...)              // item 40 (h3_cond_assembler) — deterministic AV noise
2. build_h3_packed_layout(...)                   // position_ids + segments (item 40)
3. TimeEmbedder(t) → t_emb_bf16[M, 2688]
4. ConditionProj(text_in) → cond_bf16[L, 5376]   // f32 fused bias → bf16
5. TokenRefiner(cond_bf16) → text_out_bf16       // torch bf16 refiner
6. Video/Audio PatchEmbed → patch tokens_bf16    // bf16 linear, target rows bf16
7. RoPE cos/sin from position_ids (f32)
8. AdaLN precompute (once/sample) → 6× mod tables per layer
9. Per DiT block: RMSNorm+mod (FinalLayer-style) or block AdaLN mod → qkv_rope → attn → MLP
```

Conditioning output feeds the packed multimodal sequence into the DiT backbone (item 26 attention,
item 31 MLP/fusion). The AdaLN table from step 8 is consumed by item 33's block forward.

---

## 6. Accuracy / Perf / Risk

### Accuracy targets (vs ComfyUI/torch bf16 gold, owner venv, read-only)
- ConditionProj: relL2 ≤ 1e-3 per row
- TokenRefiner: relL2 ≤ 2e-3 per layer
- PatchEmbed: relL2 ≤ 1e-3
- AdaLN mod tables: relL2 ≤ 2e-3
- QK RMSNorm+RoPE: max abs diff ≤ 2e-3 vs `rms_rope_split_half_`
- End-to-end conditioning: relL2 ≤ 3e-3 vs ComfyUI cond_in.safetensors payload

### Performance estimates (B70, oneAPI 2026.2)
- ConditionProj [L=256, 5120→5376]: ~0.1–0.3 ms
- TokenRefiner [2 layers, L=256]: ~0.5–1.5 ms
- PatchEmbed [31f, 128×72 video + 2×Ta audio]: ~1–3 ms
- AdaLN precompute [50 layers, M_all]: ~5–15 ms (dual-buffer pipeline)
- QK RMSNorm+RoPE per block: ~0.1–0.3 ms

### Risks
1. **bf16 accumulation drift**: torch may use f32 accumulation internally; our FP32 accumulation matches. Risk: low.
2. **RoPE split-half ordering**: sign convention for sin term must match `rms_rope_split_half_` exactly. Risk: medium — verify against gold.
3. **ConvRot group detection**: adaln quant group (64 vs 256) must be read from safetensors metadata. Risk: low.
4. **No compiler here**: SYCL kernels untested on B70. Risk: high — mitigate by host C++20 reference validation first.

---

## 7. Test Plan

Run on B70 (Arc Pro B70 32GB). Gold: ComfyUI/torch bf16 conditioning (owner venv, read-only).

### Unit tests (host C++20, compile anywhere)
1. `bf16_rne` vs `__float2bfloat16` semantics on edge values (0.5 ulp boundaries, NaN, Inf, denormals).
2. `gemm_f32_acc_bias_bf16_out` vs torch `F.linear` bf16 on random matrices (relL2 ≤ 1e-3).
3. `rmsnorm_bf16` vs torch RMSNorm bf16 (max abs diff ≤ 1e-3).
4. `qk_rmsnorm_rope` vs `rms_rope_split_half_` on packed QKV (max abs diff ≤ 2e-3).
5. `condition_proj` end-to-end vs ComfyUI condition_proj (relL2 ≤ 1e-3).

### B70 device tests
1. ConditionProj [L=128/256/512] relL2 vs gold.
2. TokenRefiner 2-layer relL2 vs gold.
3. PatchEmbed video+audio relL2 vs gold.
4. AdaLN pruned GEMV relL2 vs gold.
5. QK RMSNorm+RoPE max abs diff vs `rms_rope_split_half_`.
6. Full conditioning pipeline relL2 ≤ 3e-3 vs cond_in.safetensors gold.
7. Work-item count ≤ 98,304 per kernel launch (verify via SYCL profiler).
8. Single device weight copy (verify via VMMTrace/oneDNN profiler).

### Acceptance
- All unit tests pass on host C++20.
- All B70 device tests meet relL2/max-abs-diff budgets.
- No NaN/Inf in any conditioning output.
- Fallback to ComfyUI/torch path retained for unsupported shapes/dtypes.

---

## 8. Safety Rules Compliance

| Rule | Implementation |
|------|---------------|
| Kernels see device pointers only | All kernel params are `const T* device_ptr`; no host pointers in kernel launch |
| Pinned staging H2D | Weights copied once via `PinnedStagingBuffer::h2d` (pinned host → device) |
| Single kernel ≤ 98,304 work-items | Chunk M/N/S dimensions so grid size ≤ 98,304; patch embed chunks tokens ≤ 16,384 |
| No weight overcommit | StaticArena pre-allocates all weights; no per-step weight realloc |
| Independent module | New `xpu-conditioning/` directory only; no edits to existing `xpu/`, `dense/`, `p10/`, TE fallback |
| Apache-2.0 attribution | Derivative of xuan conditioning design; original code |
