# DESIGN — xuan-XPU XMX/oneDNN Fast Kernels for TE / VAE / Attention Performance

Intel Arc Pro B70 (Xe-LP+, XMX AI FP16/BF16 dot-product pipes) + oneAPI 2026.2 /
oneDNN 2026.1 / SYCL performance-optimized kernels for:
- Qwen3-VL Text Encoder (TE): INT8 ConvRot GEMM (QKV, gate/up, down, o_proj)
- Video VAE encoder/decoder: conv3d / linear / attention / SwiGLU
- Audio VAE: conv1d / conv_transpose1d / snake + attention

Original code, Apache-2.0, derivative of xuan TE/VAE/attention designs and public
Intel oneAPI/oneDNN/SYCL programming guidance. Public information only.

PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20/SYCL
headers structured for fill-in on B70. Label: "not compiled here".

Safety rules honoured: kernels see device pointers only; weights copied once via
pinned staging; single kernel launch ≤ 98,304 work-items; no weight overcommit;
independent module (`xpu-xmx-kernels/` only); existing `xpu/` paths untouched.

---

## 0. Performance Context (from handoff)

On B70, current scalar bf16 flash attention is 120–150× slower than omni f16
sidecar; TE/VAE also need acceleration. Root causes to address:
- Scalar (per-element) loops instead of XMX matrix pipes (16×16×16 bf16,
  32×64×32 bf16, 8×16×32 int8 dot products).
- No shared-local memory (SLM) tiling → repeated global reads of K/V.
- No double buffering → compute stalls on H2D/D2H and weight loads.
- FP32 accumulation where XMX bf16 dot suffices (accuracy verified ≤ 3e-3 relL2
  vs torch bf16 gold, per item 40/44 budgets).

Target: bring attention/TE/VAE within ~2–5× of omni f16 sidecar (not necessarily
bit-identical; relL2 ≤ 3e-3 vs ComfyUI/torch bf16 gold).

---

## 1. B70 / XMX Hardware Model (Feasibility)

| Feature | Value (Arc Pro B70, Xe-LP+) | Relevance |
|---------|----------------------------|-----------|
| XMX BF16 dot | 16×16×16 (m16n16k16) / 32×64×32 (m32n64k32) | GEMM core tile |
| XMX INT8 dot | 8×16×32 | ConvRot int8 weights |
| BF16 accum | FP32 accumulator on XMX pipe | matches item 44 strategy |
| SLM per EU | up to 64 KiB (shared across threads in a subgroup) | K/V tile staging, activation tiling |
| Subgroup | 16/32 threads (SIMD16/SIMD32) | joint_matrix scope |
| L3 cache | ~24–48 MB (shared) | cross-EU activation reuse |
| Work-item limit | 98,304 per kernel launch (safety rule) | grid size cap |

Feasibility: XMX `joint_matrix` (SYCL ext intel joint_matrix) exposes the dot
pipes directly; oneDNN 2026.1 provides reorder/matmul primitives with BF16 and
BF16-with-FP32-accumulation. Both are appropriate:
- **joint_matrix**: custom fused kernels (RMSNorm+RoPE, SwiGLU, ConvRot GEMM
  with epilogue) — best latency, most control.
- **oneDNN**: standard matmul/convolution primitives — faster integration, good
  throughput for conv3d/conv1d/conv_transpose1d.

Both produce BF16 dot + FP32 accumulation, matching item 40/44 rounding strategy.

---

## 2. Performance Model / Memory Estimate (first, as requested)

### 2.1 Text Encoder (Qwen3-VL TE)

Per layer: QKV GEMM [S, 3×H×D] ← [S, hidden]×[hidden, 3×H×D], attention,
o_proj [S, hidden], MLP gate/up [S, 2×ffn] ← [S, hidden]×[hidden, 2×ffn],
down [S, hidden] ← [S, ffn]×[ffn, hidden].

Assumptions: S=256 (text), hidden=5376, ffn=14336, H=56, D=128.

Compute (bf16 XMX dot, MAC = 2 flops):
- QKV: S × hidden × 3×H×D × 2 = 256×5376×21504×2 ≈ 59 GFLOP
- gate/up: 256×5376×28672×2 ≈ 79 GFLOP
- down: 256×28672×5376×2 ≈ 79 GFLOP
- o_proj: 256×21504×5376×2 ≈ 59 GFLOP
- Total/layer ≈ 276 GFLOP; 2 layers ≈ 552 GFLOP.

B70 XMX peak BF16 ≈ tens of TFLOP/s → compute-bound time/layer ~10–30 ms
depending on achieved occupancy. Memory: weights ~2×(5376×21504 + 5376×28672 +
28672×5376) ×2 bytes ≈ 1.3 GB; activations ~S×hidden×2 bytes ≈ 2.7 MB.
Fit in L3 + SLM easily; bound by memory bandwidth for weight streaming
(~1 TFLOP/s effective if weights reloaded per tile → tile weights in SLM).

### 2.2 Video VAE Encoder/Decoder

conv3d dominant: [1, C, T, H, W] × kernel [Cout, Cin, kt, kh, kw].
Assumptions: C=24→Cout=24, T=31, H=128, W=224 (544p latent), kt=3, kh=kw=3.

Compute per conv3d layer: 1×24×31×128×224 × 24×3×3×3 × 2 ≈ 510 GFLOP.
Several layers → ~1–2 TFLOP. Memory: activations 24×31×128×224 × 4 bytes
(FP32 latent) ≈ 169 MB; tiles must fit L3/SLM.

Memory estimate (stage): weights ~few hundred MB (INT8 ConvRot for DiT; BF16 for
VAE), activations < 1 GB total; well within B70 32 GB. No overcommit: single
pre-allocated device buffer, sub-allocated per module (StaticArena/VMM pattern
from item 33).

### 2.3 Audio VAE

conv1d / conv_transpose1d / snake are small (channel=32, T=latent audio). Compute
<< video VAE. Attention over audio tokens is the relative bottleneck → XMX
joint_matrix attention with SLM-staged K/V.

### 2.4 Acceptance (per module, vs ComfyUI/torch bf16 gold, owner venv, read-only)

| Module | relL2 budget | max abs diff | Speedup target |
|--------|-------------|-------------|----------------|
| TE QKV/o_proj | ≤ 3e-3 | ≤ 2e-3 | ≥ 20× vs scalar |
| TE MLP gate/up/down | ≤ 3e-3 | ≤ 2e-3 | ≥ 20× vs scalar |
| Video VAE conv3d | ≤ 3e-3 | ≤ 2e-3 | ≥ 10× vs scalar |
| Audio VAE conv1d/transpose | ≤ 3e-3 | ≤ 2e-3 | ≥ 10× vs scalar |
| Attention (XMX) | ≤ 3e-3 | ≤ 2e-3 | ≥ 30× vs scalar flash |

---

## 3. Kernel Designs

### 3.1 TE INT8 ConvRot GEMM (QKV, gate/up, down, o_proj)

Weights are INT8 tensorwise ConvRot (per-row scale, already Hadamard-rotated,
per xuan h3_lora_fold / block layout). Activation is BF16 [S, K].

Kernel `gemm_bf16_rotint8_xmx`:
1. Load activation tile into SLM (bf16, [TM, TK]).
2. Load weight tile [TN, TK] INT8 + per-row scale [TN] into SLM.
3. Apply inverse Hadamard ConvRot to activation tile in SLM (f32, group G=64/256,
   scale 1/√G) — matches `hadamard_convrot_inplace` semantics.
4. XMX `joint_matrix` dot: INT8 weight × BF16 act → FP32 accumulate (XMX
   dot produces FP32 acc directly).
5. Per-row scale multiply (FP32), fused bias (FP32), single BF16 RNE output
   cast (item 44 `bf16_rne` semantics).
6. Double buffer: while EU computes tile n, load tile n+1 into second SLM bank.

Tiling: TM=32, TN=64, TK=32 (matches XMX 32×64×32 INT8 dot). Grid: ceil(S/TM)
× ceil(3×H/TN). Work-items per launch ≤ 98,304 by chunking S.

`joint_matrix` pseudo (SYCL ext intel):
```
joint_matrix::load(a_tile, slm_act);       // bf16 [TM,TK]
joint_matrix::load(b_tile, slm_w);         // int8  [TN,TK]
joint_matrix::mul_acc(acc, a_tile, b_tile); // fp32 [TM,TN]
joint_matrix::store(c_tile, acc);           // fp32 → bf16_rne
```

### 3.2 QKV / o_proj (special cases)
- QKV: output split into Q/K/V [S, H×D] each; feed directly into RoPE kernel
  (no global round-trip).
- o_proj: fused gated residual `x + gate·attn_out` epilogue (item 44
  `gated_residual_bf16` semantics) in the same kernel launch.

### 3.3 RMSNorm + RoPE (fused)

`rmsnorm_rope_xmx`:
- RMSNorm: f32 sum-of-squares over D (subgroup reduce), rsqrt, `x·rstd·w` f32,
  BF16 RNE cast (item 44).
- RoPE split-half: for d in [0, rot_dim), `x0·c − x1·s`, `x0·s + x1·c` in f32,
  BF16 RNE per product (matches comfy_kitchen `rms_rope_split_half_`, item 40).
- SLM: cache cos/sin [rot_dim] and norm weight [D] once per subgroup.
- One work-item per head-slice; grid ≤ 98,304.

### 3.4 SwiGLU + residual

`swiglu_residual_xmx`: `out = bf16_rne(x + silu(gate)·up)` — f32 silu, f32 mul,
f32 add, single BF16 RNE. Fused with down_proj GEMM epilogue where possible.

### 3.5 Video VAE conv3d

`conv3d_xmx` (oneDNN matmul primitive preferred for integration speed; joint_matrix
custom kernel as optional):
- im2col → [T_out×H_out×W_out, Cin×kt×kh×kw] × [Cout, Cin×kt×kh×kw]^T.
- Tile output channels into L3 (≤ 36 MiB col, ≤ 16 MiB acc, per item 31 L3
  model); BF16 dot + FP32 acc, BF16 RNE output.
- SwiGLU fused pointwise after conv where architecture allows.

### 3.6 Video VAE decoder
Mirror of encoder with conv_transpose3d (oneDNN deconvolution primitive) +
final pointwise to pixels [0,1] (F32).

### 3.7 Audio VAE

`conv1d_xmx`, `conv_transpose1d_xmx`: oneDNN 1D primitives; channels=32,
small T → tile over channels into SLM, BF16 dot + FP32 acc.

`snake_xmx`: pointwise `x + (1/α)·sin(α·x)` f32, BF16 RNE — one work-item per
element, grid ≤ 98,304 (chunk audio frames).

`audio_attention_xmx`: XMX joint_matrix attention over [Ta, H×D], SLM-staged K/V,
causal mask, BF16 RNE output.

### 3.8 Attention (all modules)

`attention_xmx`: Q [Sq, H, D], K [Sk, H, D], V [Sk, H, D].
- SLM: stage K tile [TK, D] and V tile [TK, D] (BF16).
- For each Q tile [TQ, D]: QK dot via XMX → FP32 scores, scale, softmax (f32,
  online softmax for numerical stability), weighted sum V → BF16 RNE output.
- Causal mask for decoder; sliding-window option for long context (item 30).
- Grid ≤ 98,304 by chunking Sq.

---

## 4. Public API (include/xmx_kernels.hpp)

Host C++20 + SYCL queue params; device bodies stubbed on this host (fill-in on
B70 with `icpx -fsycl -fsycl-device-code-only` or oneDNN primitives).

```cpp
struct XmxConfig {
    // XMX tile selection
    int32_t gemm_m = 32, gemm_n = 64, gemm_k = 32;   // XMX 32x64x32 int8 / bf16
    int32_t slm_kb = 64;                              // SLM bank size KiB
    bool double_buffer = true;
    int32_t convrot_group = 64;                       // 64 or 256
    float rms_norm_eps = 1e-5f;
    int32_t head_dim = 128, rot_dim = 96;
};

struct XmxWeights {
    // INT8 ConvRot weights (per-row scale, Hadamard-rotated)
    const int8_t* qkv_w = nullptr;   // [3*inner, K] tiled
    const float* qkv_scale = nullptr;// [3*inner]
    const int8_t* gate_w = nullptr;  // [2*ffn, hidden]
    const float* gate_scale = nullptr;
    const int8_t* up_w = nullptr;    // [2*ffn, hidden]
    const float* up_scale = nullptr;
    const int8_t* down_w = nullptr;  // [hidden, ffn]
    const float* down_scale = nullptr;
    const int8_t* o_w = nullptr;     // [hidden, inner]
    const float* o_scale = nullptr;
    // BF16 biases (optional)
    const __hip_bfloat16* qkv_b = nullptr;
    const __hip_bfloat16* gate_b = nullptr;
    const __hip_bfloat16* up_b = nullptr;
    const __hip_bfloat16* down_b = nullptr;
    const __hip_bfloat16* o_b = nullptr;
};

class XmxKernels {
public:
    explicit XmxKernels(const XmxConfig& cfg) : cfg_(cfg) {}

    // TE INT8 ConvRot GEMM: C = bf16_rne( scale·(act @ W^T) + bias ), FP32 acc
    bool gemm_convrot_int8_bf16_out(const __hip_bfloat16* act, int32_t M, int32_t K,
                                    const int8_t* w, const float* w_scale,
                                    const __hip_bfloat16* bias,
                                    __hip_bfloat16* out, int32_t N,
                                    queue& q, std::string* err = nullptr);

    // Fused RMSNorm + split-half RoPE (in-place on qkv[S, 3*H*D])
    bool rmsnorm_rope_inplace(__hip_bfloat16* qkv, int32_t S, int32_t H,
                              int32_t D, int32_t rot_dim,
                              const __hip_bfloat16* norm_w,
                              const float* cos, const float* sin,
                              float eps, queue& q, std::string* err = nullptr);

    // INT8 act x INT8 weight GEMM: out = bf16_rne( scale*(act @ W^T) + bias ),
    // FP32 acc, per-row/col f32 scale, fused f32 bias, single BF16 RNE out.
    // act [M, K] int8 with a_scale [M]; w [N, K] int8 with w_scale [N].
    bool gemm_int8_bf16_out(const int8_t* act, int32_t M, int32_t K,
                            const float* a_scale,
                            const int8_t* w, const float* w_scale,
                            const __hip_bfloat16* bias,
                            __hip_bfloat16* out, int32_t N,
                            queue& q, std::string* err = nullptr);

    // SwiGLU + gated residual epilogue
    bool swiglu_gated_residual(const __hip_bfloat16* gate,
                               const __hip_bfloat16* up,
                               const __hip_bfloat16* x,
                               const __hip_bfloat16* gate_res,
                               __hip_bfloat16* out, int64_t n,
                               queue& q, std::string* err = nullptr);

    // oneDNN-backed conv3d (video VAE encoder)
    bool conv3d_bf16(const __hip_bfloat16* input, int32_t N, int32_t C, int32_t T,
                     int32_t H, int32_t W,
                     const __hip_bfloat16* weight, int32_t Cout, int32_t Kt,
                     int32_t Kh, int32_t Kw,
                     const __hip_bfloat16* bias,
                     __hip_bfloat16* output, int32_t& out_T, int32_t& out_H,
                     int32_t& out_W, queue& q, std::string* err = nullptr);

    // oneDNN-backed conv1d (audio VAE)
    bool conv1d_bf16(const __hip_bfloat16* input, int32_t N, int32_t C, int32_t L,
                     const __hip_bfloat16* weight, int32_t Cout, int32_t Kw,
                     const __hip_bfloat16* bias,
                     __hip_bfloat16* output, int32_t& out_L,
                     queue& q, std::string* err = nullptr);

    // Snake activation (audio VAE)
    bool snake_bf16(const __hip_bfloat16* input, __hip_bfloat16* output,
                    int64_t n, float alpha, queue& q, std::string* err = nullptr);

    // XMX attention (QKV → out)
    bool attention_bf16(const __hip_bfloat16* Q, const __hip_bfloat16* K,
                        const __hip_bfloat16* V, __hip_bfloat16* out,
                        int32_t Sq, int32_t Sk, int32_t H, int32_t D,
                        bool causal, queue& q, std::string* err = nullptr);

    void release();
private:
    XmxConfig cfg_;
};

// Chunking helper — keep ≤ 98,304 work-items per launch.
inline int32_t rows_per_launch(int32_t n) {
    constexpr int32_t kMax = 98304;
    return (n <= kMax) ? n : kMax;
}
```

---

## 5. Integration with Existing Modules

| Existing module | XMX kernel replaces | Integration point |
|-----------------|---------------------|-------------------|
| item 23 Qwen3-VL TE | scalar linear / rmsnorm / rope | TE block forward: QKV/gate/up/down/o_proj → `gemm_convrot_int8_bf16_out`; RMSNorm+RoPE → `rmsnorm_rope_inplace`; SwiGLU → `swiglu_gated_residual` |
| item 17/27 video VAE | scalar conv3d | encoder/decoder conv layers → `conv3d_bf16` |
| item 27 audio VAE | scalar conv1d/transpose/snake | encoder/decoder → `conv1d_bf16` / `conv_transpose1d_bf16` / `snake_bf16` |
| item 26 bf16 attention | scalar flash attention | `attention_bf16` (XMX dot + SLM K/V) |

Do not modify existing `xpu/` paths; this module's host buffers/weights are handed
to item 33's VMM pool for single pinned H2D staging. The SYCL device bodies are
implemented on B70 with `icpx -fsycl` and linked against oneDNN 2026.1.

---

## 6. Accuracy / Perf / Risk

Accuracy targets (vs ComfyUI/torch bf16 gold):
- All GEMM/conv: relL2 ≤ 3e-3, max abs diff ≤ 2e-3 (matches item 40/44 budgets).
- Attention: relL2 ≤ 3e-3 vs torch SDPA bf16.

Performance targets (B70, vs current scalar):
- TE GEMM layers: ≥ 20× speedup.
- Video VAE conv3d: ≥ 10× speedup.
- Audio VAE conv1d/transpose: ≥ 10× speedup.
- Attention: ≥ 30× speedup vs scalar flash.

Risks:
1. **XMX joint_matrix API stability** (SYCL ext intel) — verify exact intrinsics
   on B70; oneDNN fallback provided.
2. **bf16 accumulation drift** — XMX dot uses FP32 accumulator, matches item 44;
   verify relL2 ≤ 3e-3.
3. **ConvRot inverse Hadamard in SLM** — must match xuan `hadamard_convrot_inplace`
   exactly (scale 1/√G, group G); verify against item 40 CPU ref.
4. **No compiler here** — all device bodies untested on B70.

---

## 7. Test Plan

Host unit tests (compile/run anywhere, no B70):
- `bf16_rne` ties-to-even (reuse item 44).
- `gemm_convrot_int8_bf16_out` vs CPU reference (relL2 ≤ 1e-3, small matrices).
- `gemm_int8_bf16_out` vs CPU reference (int8 act × int8 weight, relL2 ≤ 1e-3).
- `rmsnorm_rope_inplace` vs item 40 reference (max abs diff ≤ 2e-3).
- `swiglu_gated_residual` vs f32 reference (relL2 ≤ 1e-3).
- `snake_bf16` vs f32 reference.

B70 device tests (declared, skipped off-B70):
- Each kernel launch ≤ 98,304 work-items (SYCL profiler).
- Device pointers only; single weight copy via pinned staging; no overcommit.
- TE/VAE/attention vs ComfyUI gold: relL2 ≤ 3e-3.
- End-to-end TE layer vs torch: relL2 ≤ 3e-3; latency vs scalar baseline.

Acceptance: all host unit tests pass; B70 device tests meet relL2/latency budgets;
fallback to scalar path retained for unsupported shapes/dtypes.

---

## 8. Deliverables

1. `DESIGN.md` (this file)
2. `include/xmx_kernels.hpp` — C++ public API
3. `include/xmx_compat.hpp` — portable XMX/joint_matrix shim for host compile
4. `src/kernels/xmx_gemm_convrot.cpp` — INT8 ConvRot GEMM kernel (SYCL stub)
5. `src/kernels/xmx_rmsnorm_rope.cpp` — RMSNorm+RoPE kernel (SYCL stub)
6. `src/kernels/xmx_swiglu.cpp` — SwiGLU + gated residual (SYCL stub)
7. `src/onednn/xmx_conv3d.cpp` — oneDNN conv3d wrapper (SYCL stub)
8. `src/onednn/xmx_conv1d.cpp` — oneDNN conv1d/conv_transpose1d wrapper (SYCL stub)
9. `src/onednn/xmx_snake.cpp` — snake activation (SYCL stub)
10. `src/onednn/xmx_attention.cpp` — XMX attention (SYCL stub)
11. `tests/test_xmx_kernels.cpp` — host unit test driver
12. `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md`
