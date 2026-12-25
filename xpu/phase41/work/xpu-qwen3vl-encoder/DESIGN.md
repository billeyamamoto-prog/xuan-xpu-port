# Qwen3-VL text encoder — Intel XPU standalone prototype (SYCL + oneDNN)

Scope: Qwen3-VL **text encoder** only (MiniMax-H3's TE), 50-layer LM backbone.
Vision tower handled by the caller's existing module if needed.

Public info only: Apache-2.0 xuan
(https://github.com/yixuzang01-design/xuan, src/codecs/qwen3vl/) + ComfyUI
Qwen3-VL semantics (architecture facts; no ComfyUI source copied).

Author: 外鄉人 (Orca). Independent module; does not touch your `xpu/` files.

---

## 1. Model architecture (from xuan `qwen3vl_config.hpp` / `qwen3vl_weight_map.hpp`)

Config probed from safetensors (`__metadata__.minimax_h3_te` + tensor keys):
- vocab_size, hidden_size, num_hidden_layers (50 for MiniMax-H3), num_heads,
  num_kv_heads (GQA), head_dim (=128), q_dim, kv_dim, intermediate_size,
  rms_norm_eps (=1e-6), rope_theta (=5,000,000), mrope_section = [24, 20, 20]
  (3D M-RoPE), has_final_norm.
- Quantisation: INT8 tensorwise ConvRot (per ComfyUI comfy_quant metadata,
  uint8 JSON). Weight scale f32 per output row. Weights stored already in the
  Hadamard-rotated base — do NOT rotate weights again. Activation is rotated
  on the fly (x -> H(x)) then rowwise int8 quant (scale = max|.|/127, rintf,
  clamp [-127,127]).
- Forbidden: INT4/NF4/AWQ/GPTQ (xuan rejects these).

Per-layer forward (xuan `Qwen3VLEncoder::encode`):
```
input_layernorm (bf16 rmsnorm, fp32 acc)
RMSNorm + Hadamard ConvRot + rowwise INT8 act-quant   (x -> H(x) -> int8)
Q/K/V proj  : int8 ConvRot linear (w8 a8)              -> q/k/v bf16
QK RMSNorm (per-head) + 3D M-RoPE (split-half, interleaved)
GQA causal attention (bf16, fp32 acc)                   -> attn_out bf16
o_proj (int8 ConvRot linear) + residual add (fp32 acc)
post_attn_layernorm -> RMSNorm + ConvRot + act-quant
gate_proj + up_proj (int8 ConvRot linear)               -> bf16
SwiGLU -> down_proj (int8 ConvRot linear)               -> bf16
residual add (fp32 acc)
```
Output: hidden [S, hidden] bf16 on host (fp32 residual stream internally).

M-RoPE: 3D position_ids [3, S], split-half interleaved RoPE per section
(sec0/sec1/sec2 over head_dim/2 dims each), theta 5e6, matching ComfyUI
`precompute_freqs_cis`.

---

## 2. Module layout

```
include/qwen3vl_encoder_xpu.hpp   public API + config + runtime buffers
src/sycl_kernels.hpp              kernel declarations
src/sycl_kernels.cpp              kernel bodies (scalar SYCL, correct-first)
src/qwen3vl_encoder_xpu.cpp       host driver: probe/stage/encode + safetensors mmap
CMakeLists.txt / BUILD.md / BENCHMARK.md
DESIGN.md                         this document
```

`CMakeLists.txt` is omitted intentionally — direct `icpx -fsycl` compile (BUILD.md)
is simpler for a single translation-unit prototype; add CMake when integrating.

---

## 3. Public API

```cpp
namespace xpu_qwen3vl {

struct Qwen3VLConfig { vocab_size, hidden_size, num_hidden_layers, num_heads,
                       num_kv_heads, head_dim, q_dim, kv_dim, intermediate_size,
                       rms_norm_eps, rope_theta, mrope_section{24,20,20},
                       convrot_groupsize=64, max_seq_len=6144 };

struct QuantWeightView { const int8_t* qweight; const float* w_scale; int32_t N, K; };
struct RuntimeBuffers { ... device views ... };  // filled by stage()

struct EncodeResult {
    std::vector<__hip_bfloat16> hidden_bf16;  // [S, hidden] host
    std::vector<float> hidden_f32;            // [S, hidden] host (optional)
    int32_t seq_len, hidden_size;
};

class Qwen3VLEncoderXpu {
public:
    bool open_and_probe(const std::string& safetensors_path, std::string* err = nullptr);  // host mmap, 0 GPU
    bool is_probed() const;  const Qwen3VLConfig& config() const;
    size_t plan_device_bytes(int32_t max_seq_len) const;   // worst-case device bytes
    bool stage(queue& q, void* device_buffer, size_t device_bytes, std::string* err = nullptr);
    // One device copy of weights through the caller-provided buffer.
    bool is_staged() const;  void release();
    bool encode(const int32_t* token_ids, int32_t S, const int64_t* mrope_pos_3xs,
                EncodeResult& out, std::string* err = nullptr);
};
}
```

`stage()` receives ONE device buffer (from your VMM pool) and sub-allocates all
weight + activation views inside it; weights are copied once (`q.memcpy` per
tensor). Kernels only see device pointers. `encode()` is synchronous on the
queue (caller waits).

---

## 4. Kernel map (`src/sycl_kernels.*`)

| xuan op | XPU kernel | notes |
|---|---|---|
| embed_tokens | `launch_embed_lookup_bf16_to_f32` | gather [S, hidden] fp32 |
| input/post_attn layernorm + ConvRot + act-quant | `launch_rmsnorm_f32_convrot_quant_i8` | fused rmsnorm+H(x)+rowwise int8 |
| Q/K/V/o/gate/up/down proj | `launch_gemm_i8_bf16` | int8 a x int8 w, fp32 acc, bf16 out |
| QK rmsnorm + M-RoPE | `launch_qk_rmsnorm_mrope_bf16` | per-head rmsnorm + 3D split-half RoPE |
| M-RoPE table | `launch_build_mrope_cos_sin_f32` | cos/sin [S, head_dim/2] |
| GQA causal attn | `launch_gqa_causal_attn_wmma_bf16` | fp32 online softmax, scalar |
| SwiGLU + ConvRot + quant | `launch_swiglu_convrot_quant_i8` | silu(gate)*up -> H(x) -> int8 |
| residual add | `launch_residual_add_bf16_to_f32` | fp32 acc |
| casts | `launch_f32_to_bf16`, `launch_bf16_to_f32` | |

Every kernel launch batches the 1-D index space at **<= 98,304 work-items per
launch** (`for_each_1d`), honoring the port cap. Queue is in-order so dependent
launches execute in program order.

---

## 5. Correctness-first numeric notes

- The prototype kernels are scalar SYCL (correctness first). RelL2 vs ComfyUI
  gold target: per-layer ≤ 3e-3, full output ≤ 2e-3 (matches xuan's isolated
  parity ~0.9e-3–2.1e-2).
- The M-RoPE / attention / gemm inner loops should be replaced on B70 with
  `ext::oneapi::experimental::matrix` (joint_matrix, bf16 16x16x16 / 32x64x32)
  or oneDNN matmul for throughput — API surface unchanged.
- bf16 residual stream with fp32 accumulation (xuan pattern); optional round
  hidden to bf16 each layer for exact parity.

---

## 6. Memory model (safety rules honored)

1. Kernels use device pointers only — host never dereferences a device pointer.
2. Weights copied **once** to device at `stage()` through the caller's buffer;
   no duplicate weight loads, no overcommit.
3. `plan_device_bytes()` reports worst-case device bytes before allocation;
   Stage A budget < 29 GiB on B70 32 GB (mirrors xuan's `kStageAVramBudgetBytes`).
4. Activations are a single reused buffer set across layers (not per-layer
   allocated); integrator should wire into VMM pool / arena reuse.
5. Per-launch work-item cap 98,304 enforced by `for_each_1d` batching.

Rough activation bytes per layer at S=6144, hidden=4096:
hidden_f32 ~100 MB + norm_buf/q/k/v/attn_out/proj_out/mlp_* ~ dozens of MB;
total well under the 29 GiB ceiling with room for KV cache if added later.

---

## 7. Fast-path roadmap (oneDNN / XMX)

After numeric green, swap the scalar inner loops:
- int8 ConvRot linear -> oneDNN `matmul` (u8/s8) with on-the-fly Hadamard pad
  or ESIMD kernel; weights reordered to blocked layout at `stage()`.
- GQA attention -> ESIMD/joint_matrix block flash attention with KV cache.
- M-RoPE -> ESIMD cos/sin + apply.

These stay inside `sycl_kernels.*`; `qwen3vl_encoder_xpu.hpp` API unchanged.

**phase 37 update:** the joint_matrix fast paths and the full
VRAM/parity analysis are implemented + documented in `NOTES-IMPL.md`
(int8 8×16×32 tiles; bf16 32×64×32/16×16×16 with per-GEMM bf16 mirrors —
weights stay int8 in VRAM; default OFF, fail-closed; see also §7a below and
`tests/`).

---

## 8. XMX fast-path integration (xpu-xmx-kernels)

TE delegates the compute-heavy ops to `xpu-xmx-kernels::XmxKernels` when
`Qwen3VLConfig.use_xmx == true` and `-DXPU_USE_XMX_KERNELS=ON` is set:

| TE op | XMX kernel | Notes |
|-------|-----------|-------|
| Q/K/V proj (int8 act × int8 w) | `gemm_int8_bf16_out` | per-row/col f32 scale, fp32 acc, bf16 out |
| o_proj (bf16 act × int8 w) | `gemm_convrot_int8_bf16_out` | bf16 act matches XMX act input |
| gate/up proj (int8 act × int8 w) | `gemm_int8_bf16_out` | shared `quant_a` input |
| down_proj (int8 act × int8 w) | `gemm_int8_bf16_out` | after SwiGLU+ConvRot+quant |
| QK RMSNorm+RoPE | `rmsnorm_rope_inplace` (rot_dim=0) | RMSNorm only; M-RoPE stays scalar |
| SwiGLU | `swiglu_gated_residual` | silu(gate)·up → bf16 |

Integration pattern in `encode()`:
```cpp
bool xmx_ok = false;
#ifdef XPU_USE_XMX_KERNELS
if (use_xmx) {
    xmx_ok = xmx.gemm_int8_bf16_out(quant_a, S, hidden, quant_scale,
                                    qweight, w_scale, nullptr, q, q_dim, q, &xerr);
}
#endif
if (!xmx_ok) {
    kernels::launch_gemm_i8_bf16(...);  // scalar fallback
}
```

Fallback rules:
- `use_xmx == false` → scalar SYCL everywhere (unchanged behavior).
- Any XMX call reports error → fall through to scalar SYCL for that op.
- relL2 target: XMX vs scalar within numerical noise (< 1e-3); full output vs
  ComfyUI gold ≤ 2e-3; zero NaN.

## 7a. phase 37 XMX modes (TE_GEMM_MODE) — replaces the §8 xpu-xmx-kernels route

`xpu-xmx-kernels` is a host-reference stub (Phase 36 §5), so the TE now ships
its OWN in-spec joint_matrix GEMMs (`src/xmx_fastpath.*`), opt-in per encode:

| TE_GEMM_MODE | pipeline | GEMM | parity vs gold |
|---|---|---|---|
| `scalar` (default) | gold-faithful fp32 | `launch_gemm_f32_i8w` | 8.3e-6 (measured) |
| `ilp`/`vec`/`ilp2`/`coal` | gold-faithful fp32 | phase 36 variants | 7.4e-6 / bit-identical / ... |
| `i8scalar` | xuan w8a8 (int8 act quant) | `launch_gemm_i8_f32` | κ·2.6e-3 (κ probe) |
| `xmxi8` | xuan w8a8 | int8 joint_matrix 8×16×32 (exact sint32 acc) | ≈ i8scalar; fail-closed → i8scalar |
| `xmxbf16` | gold-faithful fp32 | bf16 joint_matrix 32×64×32/16×16×16 | κ·1.3e-3; fail-closed → scalar |

Full analysis, κ measurement procedure and the B70 checklist: NOTES-IMPL.md.
VRAM delta of the fast paths: +598 MiB reserved scratch (see RuntimeBuffers).

---

## 9. Risks & limits

- **Not compiled here** (no DPC++/B70). Validate on B70 with oneAPI 2026.2.
- Scalar kernels are correct-but-slow; throughput target is the oneDNN/XMX fast path.
- `hadamard_convrot_inplace` uses a stack buffer capped at 16384 elements in the
  prototype; tile K for larger intermediate sizes on B70.
- `launch_qk_rmsnorm_mrope_bf16` signature keeps q/k separate (host launches
  twice) — matches xuan's split q/k rmsnorm.
- Vision spans / deepstack merger are out of scope for this text-encoder module.

---

## 9. Acceptance (handoff)

- Hidden output relL2 vs ComfyUI gold ≤ 2e-3 (text only).
- per-layer relL2 ≤ 3e-3; per-op ≤ 3e-3.
- Single device weight copy; `plan_device_bytes()` within 29 GiB.
- No changes to existing dense/p10 or TE fallback paths.
