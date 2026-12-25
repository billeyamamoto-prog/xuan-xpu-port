# DESIGN — xuan-XPU Exact-BF16 Elementwise + Bit-Exact GEMM Accumulation

MiniMax-H3 (xuan, Apache-2.0) elementwise ops + GEMM accumulation strategy ported to standalone
host C++20 (no Intel XPU / B70 needed). Targets the residual accuracy gap left after packed-x /
dequant-weights / bf16-GEMM bit-exact work: RMSNorm/RoPE rounding (qkv_rope ~6.8e-5 vs vendor
comfy_kitchen), elementwise bf16 rounding (SwiGLU, residual add, normalization) amplified by
chaotic conditioning.

Original code, Apache-2.0, derivative of xuan src/kernels/rmsnorm_rope.hip
(bf16_round_f32 / split-half RoPE), src/kernels/bf16_gemm.hip (FP32 accumulation, fused bias,
bf16 output cast), and src/models/h3/h3_modules.* (RMSNorm+mod, SwiGLU).
Public information only.

PROTOTYPE: pure host C++20, compiles/runs standalone (no DPC++, no B70, no GPU). SYCL device
kernels structured for fill-in on B70 (BUILD.md). Label: "host prototype, not compiled on B70".

Safety rules honoured: independent module (`xpu-elementwise/` only); no edits to existing `xpu/`,
`dense/p10`, TE fallback; no private files/keys/personal data; device pointers only in kernels;
single kernel launch ≤ 98,304 work-items; no weight overcommit.

---

## 1. Scope — Elementwise + GEMM Accumulation Components

| # | Component | Input | Output | Precision / rounding rule |
|---|-----------|-------|--------|---------------------------|
| 1 | RMSNorm | x_bf16 [rows, dims], w_bf16 [dims], eps | y_bf16 [rows, dims] | f32 accum of x², rsqrt in f32, y = x·rstd·w in f32, **single bf16 RNE cast** at output |
| 2 | RoPE (split-half / interleaved) | x_bf16 [.., D], cos_f32, sin_f32, rot_dim | x_rope_bf16 | f32 RMSNorm (shared), f32 angle·rotation, **bf16 RNE per output element** (matches comfy_kitchen rms_rope_split_half_) |
| 3 | SwiGLU | gate_bf16 [.., ffn], up_bf16 [.., ffn] | out_bf16 [.., ffn] | silu(gate) in f32, mul(up) in f32, **single bf16 RNE cast** |
| 4 | Residual add | x_bf16, delta_bf16 | out_bf16 | f32 upcast add, **single bf16 RNE cast** |
| 5 | Gated residual | gate_bf16·x + residual | out_bf16 | f32 mul+add, **single bf16 RNE cast** |
| 6 | bf16 GEMM accumulation | A_bf16[M,K], W_bf16[K,N], bias_f32[N] | C_bf16[M,N] | **FP32 accumulation**, K-order contiguous; optional K-split + f32 tree reduction; fused bias in f32; **single bf16 RNE output cast** |

Core rule shared by every op: **compute in f32, cast to bf16 exactly once at the output via
round-to-nearest-even (RNE)**. No intermediate bf16 casts inside accumulation loops.

---

## 2. bf16 Round-to-Nearest-Even (RNE) — the primitive

Matches xuan `bf16_round_f32` / `rms_rope_split_half_`:

```
u = bits(float v)                                  // IEEE-754 f32 bits
if (is NaN) -> canonical bf16 NaN: (u>>16) | 0x0040
u += 0x7FFF + ((u >> 16) & 1u)                     // RNE: add 0x7FFF + round bit (bit 16)
result = (u >> 16)                                 // top 16 bits = bf16
```

Equivalent: `bf16_rne(v) = bits_to_f32(f32_to_bf16_rne(v))`. One cast, round-to-nearest-even,
ties-to-even. This is the exact torch/XPU bf16 cast semantics.

---

## 3. Component Designs

### 3.1 RMSNorm

```
rstd = 1 / sqrt( (1/dims) * sum_d x[d]^2 + eps )     // f32, eps inside sqrt
y[d] = bf16_rne( f32(x[d]) * rstd * f32(w[d]) )
```

- Accumulate sum of squares in **f32** (double optional for reference).
- `rstd` computed in f32.
- Weight `w` is bf16, upcast to f32 before multiply.
- **Single bf16 RNE cast** at output. Weight rounding: w is stored bf16; upcast is exact
  (bf16→f32 is lossless), no additional rounding.
- Cast timing: no intermediate bf16 cast between rsqrt, multiply, and output.

Matches xuan `launch_rmsnorm_bf16` / `apply_rmsnorm_rope_d128_r96_pk` (rsqrt of row16_sum·(1/D)+eps,
then `v * rstd * nw`, then bf16 pack).

### 3.2 RoPE (split-half / interleaved)

```
x_norm[d] = bf16_rne( f32(x[d]) * rstd * f32(w[d]) )   // RMSNorm, bf16 RNE (shared with QK norm)
for d in [0, rot_dim):       // rotary half
    x0 = f32(x_norm[d]);  x1 = f32(x_norm[d + half])
    c = cos_table[d];       s = sin_table[d]
    x_rope[d]     = bf16_rne( x0*c - x1*s )     // first product rounded to bf16
    x_rope[d+h]   = bf16_rne( x0*s + x1*c )
for d in [rot_dim, D):       // pass-through
    x_rope[d] = x_norm[d]                               // already bf16
```

Key precision points:
- **cos/sin table precision**: tables in f32 (computed once on host from position_ids + inv_freq).
  Angle = position · inv_freq; inv_freq = theta^(-2d/D) in f32. cos/sin in f32 via stdlib.
- **split-half vs interleaved**: xuan uses split-half (first rot_dim/2 dims rotate with partner at
  d+half_rot). Interleaved variant rotates (d, d+1) pairs — selectable via flag; same rounding rule.
- **First product rounding**: xuan `rms_rope_split_half_` rounds **each** of `x0·c − x1·s` and
  `x0·s + x1·c` to bf16 individually (not f32 accumulate then one cast). We replicate exactly:
  each product term computed in f32, then `bf16_rne` on the sum. This matches vendor
  comfy_kitchen within ~6.8e-5.
- QK norm shares RMSNorm; K and Q use separate norm weights.

### 3.3 SwiGLU

```
gate_f32 = f32(gate_bf16)          // lossless upcast
up_f32   = f32(up_bf16)
silu_f32 = gate_f32 / (1 + exp(-gate_f32))   // f32 sigmoid, then mul
out[d]   = bf16_rne( silu_f32 * up_f32 )
```

- sigmoid in f32 (`1/(1+exp(-x))`), multiply in f32, **single bf16 RNE cast** at output.
- No intermediate bf16 cast between silu and multiply.
- Matches xuan `launch_swiglu_bf16` / token refiner MLP.

### 3.4 Residual add / gated residual

Plain residual:
```
out[d] = bf16_rne( f32(x[d]) + f32(delta[d]) )
```

Gated residual (xuan `GemmFusedGatedResidualDesc`, `x = x + gate·attn_out` per segment):
```
out[d] = bf16_rne( f32(x[d]) + f32(gate[d]) * f32(attn_out[d]) )
```
- gate is bf16 (from AdaLN), upcast to f32; multiply then add in f32; single bf16 RNE cast.
- Segmented: per-row gate from `shift_msa/scale_msa/gate_msa` tables; gate indexed by mod_row.

### 3.5 bf16 GEMM accumulation (bit-exact strategy)

```
acc[m][n] = 0.0f                          // f32 private accumulator
for k in 0..K-1 (contiguous, K-order):
    acc[m][n] += f32(A[m][k]) * f32(W[n][k])   // f32 multiply-add
if (bias) acc[m][n] += f32(bias[n])            // fused bias in f32
C[m][n] = bf16_rne(acc[m][n])                  // single bf16 RNE output cast
```

**Bit-exactness vs torch:**
- torch bf16 matmul on XPU/CPU accumulates in f32 (typically). Our f32 K-order accumulation
  matches within 1 ulp per element.
- To be *bit-exact*, the accumulation order must match torch's. We document:
  - Default: sequential K-order (contiguous inner loop) — closest to reference.
  - K-split for large K: split K into tiles, accumulate per-tile in f32, then **f32 tree
    reduction** of partial sums. Tree reduction order differs from sequential → may differ by
    1 ulp. RelL2 typically < 1e-4; acceptable when bit-exact not required.
- For *bit-exact* requirement: disable K-split, use sequential K-order; verify against torch
  gold bit-for-bit on small matrices, then relL2 budget on large.

**Work-items / safety:** one work-item per output row (M rows per launch). Chunk M so
`rows_per_launch ≤ 98,304`. For very large M·N, tile N too but keep total launched work-items
≤ 98,304 per kernel.

---

## 4. Public API (include/elementwise_xpu.hpp)

Host C++20, zero GPU. queue/stream params accepted for SYCL fill-in on B70.

```cpp
struct ElemConfig {
    float rms_norm_eps = 1e-5f;
    float qk_norm_eps = 1e-5f;
    int32_t head_dim = 128, rot_dim = 96;   // rot_dim <= head_dim, even
    bool rope_interleaved = false;          // false = split-half (xuan default)
};

struct ElementwiseWeights {
    const __hip_bfloat16* rms_w = nullptr;       // [dim]
    const __hip_bfloat16* q_norm_w = nullptr;    // [head_dim]
    const __hip_bfloat16* k_norm_w = nullptr;    // [head_dim]
};

class ElementwiseXpu {
public:
    // 1. RMSNorm: y = bf16_rne( x * rsqrt(mean(x^2)+eps) * w ), f32 accum
    bool rmsnorm_bf16(const __hip_bfloat16* x, const __hip_bfloat16* w,
                      __hip_bfloat16* y, int32_t rows, int32_t dims,
                      float eps, queue& q, std::string* err=nullptr);

    // 2. QK RMSNorm + split-half RoPE, in-place on packed qkv[S, 3*H*D]
    bool qk_rmsnorm_rope(__hip_bfloat16* qkv, int32_t S, int32_t H, int32_t D,
                         int32_t rot_dim, const float* cos_f32, const float* sin_f32,
                         float eps, queue& q, std::string* err=nullptr);

    // 3. SwiGLU: out = bf16_rne( silu(gate) * up ), f32
    bool swiglu_bf16(const __hip_bfloat16* gate, const __hip_bfloat16* up,
                     __hip_bfloat16* out, int32_t rows, int32_t ffn,
                     queue& q, std::string* err=nullptr);

    // 4. Residual add: out = bf16_rne(x + delta)
    bool residual_add_bf16(const __hip_bfloat16* x, const __hip_bfloat16* delta,
                           __hip_bfloat16* out, int64_t n, queue& q,
                           std::string* err=nullptr);

    // 5. Gated residual: out = bf16_rne(x + gate * value), per-element gate
    bool gated_residual_bf16(const __hip_bfloat16* x, const __hip_bfloat16* gate,
                             const __hip_bfloat16* value, __hip_bfloat16* out,
                             int64_t n, queue& q, std::string* err=nullptr);

    // 6. bf16 GEMM: C = bf16_rne( A@W^T + bias ), FP32 accum, K-order
    bool gemm_bf16_f32acc_bias_bf16out(const __hip_bfloat16* A, const __hip_bfloat16* W,
                                       const float* bias, __hip_bfloat16* C,
                                       int32_t M, int32_t N, int32_t K,
                                       bool k_split, int32_t k_tile,
                                       queue& q, std::string* err=nullptr);

    void release();
private:
    ElemConfig cfg_;
};

// Chunking helper: keep ≤ 98,304 work-items per launch.
inline int32_t rows_per_launch(int32_t n);   // min(n, 98304)
```

Standalone helpers (compile on any C++20 host):
```
uint16_t f32_to_bf16_rne(float v);   // RNE, matches xuan bf16_round_f32
float    bf16_rne(float v);
void     gemm_bf16_f32acc_bias_bf16out_reference(...);  // host sequential K-order
```

---

## 5. Integration with item 26 (attention) + item 40 (conditioning)

- item 40 QK RMSNorm+RoPE → use `ElementwiseXpu::qk_rmsnorm_rope` (replaces ad-hoc kernel;
  same `bf16_round_f32` semantics, split-half).
- item 40 RMSNorm+mod → `rmsnorm_bf16` then modulate.
- Token refiner MLP (item 40) → `swiglu_bf16` + `residual_add_bf16`.
- DiT block MLP (item 31 fusion) → `swiglu_bf16` + `gated_residual_bf16`.
- ConditionProj / PatchEmbed GEMM (item 40) → `gemm_bf16_f32acc_bias_bf16out` with fused bias.

All read device pointers only; weights staged once via pinned buffer; chunked to ≤ 98,304
work-items. Do not modify existing xpu/ paths.

---

## 6. Accuracy / Perf / Risk

Accuracy targets (vs ComfyUI/torch bf16 gold, owner venv, read-only):
- RMSNorm: relL2 ≤ 1e-4 per row
- QK RMSNorm+RoPE: max abs diff ≤ 7e-5 (match qkv_rope 6.8e-5 vs comfy_kitchen)
- SwiGLU: relL2 ≤ 1e-4
- Residual/gated residual: max abs diff ≤ 2e-4
- GEMM sequential K-order: bit-exact vs torch on small; relL2 ≤ 1e-4 on large
- GEMM K-split + tree reduction: relL2 ≤ 5e-4 (1-ulp differences acceptable)

Performance estimates (host reference, B70 device TBD):
- RMSNorm/RoPE/SwiGLU/residual: memory-bandwidth bound, ~0.05–0.3 ms per typical layer
- GEMM: compute-bound on B70; FP32 accum in registers; K-split improves occupancy for large K

Risks:
1. **RoPE first-product rounding**: must round each of the two products individually to bf16;
   fusing into one f32 then one cast diverges ~6.8e-5. Mitigated: replicate exactly.
2. **GEMM accumulation order**: tree reduction ≠ sequential; document relL2 budget. Bit-exact
   requires K-split disabled.
3. **cos/sin table**: f32 table vs torch f32 table — identical if same inv_freq formula.
4. **No compiler here**: host C++20 reference only; SYCL fill-in on B70.

---

## 7. Test Plan

Host unit tests (compile/run anywhere, no B70):

1. `bf16_rne` at tie values: 0.5→0, 1.5→2, 2.5→2, 3.5→4 (ties-to-even); NaN → canonical.
2. `rmsnorm_bf16` vs double-precision reference (relL2 ≤ 1e-4).
3. `qk_rmsnorm_rope` vs manual split-half implementation (max abs diff ≤ 7e-5); compare
   split-half vs interleaved flag.
4. `swiglu_bf16` vs f32 reference (relL2 ≤ 1e-4).
5. `residual_add_bf16` / `gated_residual_bf16` vs f32 (max abs diff ≤ 2e-4).
6. `gemm_bf16_f32acc_bias_bf16out` sequential vs torch `F.linear` bf16 gold (bit-exact small,
   relL2 ≤ 1e-4 large); K-split relL2 ≤ 5e-4.
7. End-to-end: RMSNorm → RoPE → SwiGLU → residual chain vs ComfyUI layer gold (relL2 ≤ 2e-4).

B70 device tests:
- Each kernel launch ≤ 98,304 work-items (SYCL profiler).
- Device pointers only; single weight copy; no overcommit.

Acceptance: all host unit tests pass; B70 device tests meet budgets; fallback to torch path
retained for unsupported shapes/dtypes.

---

## 8. Deliverables

1. `DESIGN.md` (this file)
2. `include/elementwise_xpu.hpp` — C++ public API
3. `include/bf16_rne.hpp` — portable bf16 RNE primitive
4. `src/elementwise_xpu.cpp` — host C++20 reference (compilable with g++ -std=c++20)
5. `tests/test_elementwise.cpp` — host unit test driver
6. `BUILD.md`, `BENCHMARK.md`
