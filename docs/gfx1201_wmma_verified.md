# R9700 (`gfx1201`) Native Wave32 WMMA & Attention Reference Notes

Hardware-verified ISA, register-layout, and numerical reference notes for native RDNA4 (`gfx1201`) Wave32 kernels in `xuan` (`--offload-arch=gfx1201 -O3 -ffp-contract=off -mno-wavefrontsize64 -std=c++20`).

## 1. Native RDNA4 Wave32 WMMA Builtins (`16x16x16`)

```cpp
using i32x2  = int     __attribute__((ext_vector_type(2)));  // 8 bytes = 8 x int8 / 8 x fp8_e4m3
using i32x8  = int     __attribute__((ext_vector_type(8)));  // 8 x int32 accumulator
using f32x8  = float   __attribute__((ext_vector_type(8)));  // 8 x float accumulator
using bf16x8 = __bf16  __attribute__((ext_vector_type(8)));  // 16 bytes = 8 x bf16

// Computes C[16, 16] = A[16, 16] @ B_T[16, 16]^T
// where A is [M=16, K=16] row-major and B_T is [N=16, K=16] row-major (i.e., B[K=16, N=16] col-major).
c_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_i8, true, b_i8, c_i32, false);
c_f32 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_bf16, b_bf16, c_f32);
c_f32 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_fp8, b_fp8, c_f32);
```

### Unified Wave32 Register Layout (Identical Across INT8, BF16, and FP8 E4M3)
Let `lane = threadIdx.x & 31`, `half = lane >> 4` (`0` or `1`), and `idx16 = lane & 15` (`0..15`):
- **Operand A** (`[M=16, K=16]` row-major): `lane` holds 8 contiguous elements `A[m = idx16, k = half*8 + 0..7]` (`64`-bit `i32x2` for INT8/FP8, `128`-bit `bf16x8` for BF16).
- **Operand B** (`B_T[N=16, K=16]` row-major): `lane` holds 8 contiguous elements `B_T[n = idx16, k = half*8 + 0..7]`.
- **Accumulator C** (`[M=16, N=16]`): `c[r]` (`r = 0..7`) maps to **`C[m = half*8 + r, n = idx16]`**.
  - All 8 accumulator elements held by a single `lane` share column `n = idx16` across contiguous rows `m = half*8 + 0..7`.
  - **Zero-Transpose Attention Mapping**: Computing `S_T = K @ Q^T` (`A = K_tile [16, 16]`, `B_T = Q_tile [16, 16]`) places `c[r] = S[q = idx16, k = half*8 + r]` so all 8 elements in a `lane` belong to the same query row `q = idx16` across 8 contiguous keys. Online row-max and row-sum reductions require only an intra-lane 8-element reduction plus a single cross-half swap (`lane ^ 16`, zero `ds_bpermute`), and the packed FP8 probabilities `P` are already in the exact `B_T[q = idx16, k = half*8 + 0..7]` register layout required by `O_T = V^T @ P^T` (`A = V^T [D=16, K=16]`, `B_T = P [Q=16, K=16]`), with zero LDS round-trips and zero `ds_bpermute`.
- **FP8 Format**: `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12` consumes **OCP FP8 E4M3 (`fn`, exponent bias = 7)** (`1.0f = 0x38`, `16.0f = 0x58`, finite range `[-448.0f, 448.0f]`).
- **Hardware FP8 Packing Builtin**:
```cpp
// __builtin_amdgcn_cvt_pk_fp8_f32(float a, float b, int old, bool word_sel)
// word_sel=false writes bytes[0,1] (a->byte0, b->byte1); word_sel=true writes bytes[2,3] (a->byte2, b->byte3).
// Arbitrary float inputs (e.g., V) must be clamped to [-448.0f, 448.0f] before conversion.
__device__ __forceinline__ int pack_4xf32_to_fp8_e4m3(float a, float b, float c, float d) {
    int lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
}
// Compiles to 2x v_cvt_pk_fp8_f32. All 32 lanes in the wave must execute WMMA instructions uniformly.
```
- **Cross-Half Wave32 (`lane ^ 16`) Hardware Exchange**:
```cpp
// Compiles to a single v_permlanex16_b32 instruction (ds_bpermute == 0).
__device__ __forceinline__ float swap_half_wave32(float v) {
    int bits = __float_as_int(v);
    int swapped = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
    return __int_as_float(swapped);
}
```
- **Attention Tensor & Online Softmax Scaling Layout**:
  - `Q_i8`: `[H, NQ * 64, 128]` `int8` + `Q_scale`: `[H, NQ * 64]` `f32` (per-token); centered `K_c = K - mean_t(K)` quantized to `K_i8`: `[H, NK * 64, 128]` `int8` + `K_scale`: `[H, NK]` `f32` (per-64-key block).
  - `V_T_fp8`: pre-transposed and quantized to `[H, NK, 128, 64]` `fp8_e4m3` + `V_scale`: `[H, 128]` `f32` (per-head-channel shared across all KV blocks, allowing `O_T = V^T @ P^T` to accumulate directly in `f32x8 o_acc[8]`).
  - **Exact Power-of-Two Probability Scaling (`256.0f`)**: Both Dense and Spark WMMA kernels bias the base-2 softmax exponent by `+8.0f` (`neg_m_shifted = 8.0f - fmaxf(m_i, -1e20f)`), scaling unnormalized probabilities `P` by exact $2^8 = 256.0\text{f} \le 448.0\text{f}$ via fused `fmaf` before `pack_4xf32_prob_to_fp8_e4m3`. In Dense attention (and Spark without tail), both `o_acc` and `l_i` carry the exact `256.0f` factor so it cancels losslessly in `o_acc * (v_scale[h, d] / l_i)`; when merging exact blocks with the unscaled pooled tail `(m_tail, l_tail, o_tail)` in Spark attention, `l_exact = l_i * (1.0f / 256.0f)` and `exact_mul = (alpha_exact * (1.0f / 256.0f)) / l_final` restore exact scale.

## 2. Reference Oracle Safetensors Inventory

### `build/oracle_hadamard.safetensors`
- `x_g64_bf16` (BF16 `[16, 2688]`), `x_g64_f32` (F32 `[16, 2688]`), `y_g64_f32` (F32 `[16, 2688]`)
- `q_g64` (I8 `[16, 2688]`), `scale_g64` (F32 `[16]`)
- `q_g64_silu` (I8 `[16, 2688]`), `scale_g64_silu` (F32 `[16]`)
- `x_g256_bf16` (BF16 `[16, 5376]`), `x_g256_f32` (F32 `[16, 5376]`), `y_g256_f32` (F32 `[16, 5376]`)
- `q_g256` (I8 `[16, 5376]`), `scale_g256` (F32 `[16]`)

### `build/oracle_b0_s1024.safetensors`
- Inputs: `x_in` (BF16 `[1024, 5376]`), `t_emb` (BF16 `[3, 2688]`), `mod_segments` (I32 `[5, 3]`), `cos` (F32 `[1024, 48]`), `sin` (F32 `[1024, 48]`)
- AdaLN: `adaln_raw` / `adaln_deq` (BF16 `[3, 96768]`), `adaln_6` (BF16 `[6, 9, 5376]`)
- Block 0 intermediates and outputs: `norm1_mod_q` (I8 `[1024, 5376]`), `norm1_mod_scale` (F32 `[1024]`), `qkv_out` (BF16 `[1024, 21504]`), `q_rope` / `k_rope` / `v_in` (BF16 `[1024, 56, 128]`), `attn_dense_out` / `attn_spark_out` (BF16 `[1024, 7168]`), `after_attn_res` (BF16 `[1024, 5376]`), `fc1_out` (BF16 `[1024, 28672]`), `swiglu_q` (I8 `[1024, 14336]`), `swiglu_scale` (F32 `[1024]`), `mlp_out` (BF16 `[1024, 5376]`), `block_out_dense` / `block_out_spark` (BF16 `[1024, 5376]`)
- Additional 64-row reference slices: `qkv_deq64`, `out_ck64`, `out_deq64`, `h2_mod64`, `fc1_deq64`, `fc2_deq64`
