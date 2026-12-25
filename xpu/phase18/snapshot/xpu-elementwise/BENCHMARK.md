# Benchmark / verification plan — exact-bf16 elementwise + GEMM accumulation

Run host unit tests (compile/run anywhere, no B70):

```bash
./xpu_elementwise_test
```

## Host unit tests (C++20)

| Test | What it checks |
|------|----------------|
| bf16 RNE | ties-to-even (0.5→0, 1.5→2, 2.5→2, 3.5→4), non-tie nearest, NaN canonical |
| RMSNorm | vs double-precision reference, relL2 < 1e-4 |
| QK RMSNorm+RoPE | vs manual split-half impl, max abs diff < 7e-5 (matches qkv_rope 6.8e-5) |
| SwiGLU | vs f32 reference, relL2 < 1e-4 |
| Residual add | vs f32, max abs diff < 2e-4 |
| Gated residual | vs f32, max abs diff < 2e-4 |
| GEMM sequential | bit-exact vs reference (~0 relL2) |
| GEMM K-split | relL2 < 5e-4 (≤1 ulp tree-reduction differences) |

## Cross-validation vs ComfyUI / torch gold (owner venv, read-only)

- RMSNorm / RoPE / SwiGLU / residual: match vendor comfy_kitchen rms_rope_split_half_
  and torch bf16 semantics within budgets above.
- GEMM sequential K-order: bit-exact vs torch `F.linear` bf16 on small matrices;
  relL2 ≤ 1e-4 on large matrices.
- End-to-end layer chain (RMSNorm → RoPE → SwiGLU → residual): relL2 ≤ 2e-4 vs
  ComfyUI layer gold.

## B70 device tests (when ported to SYCL)

- Each kernel launch ≤ 98,304 work-items (SYCL profiler / kernel inspector).
- Device pointers only in kernels; no host pointers.
- Single weight copy via pinned staging; no per-step realloc; no weight overcommit.

## Acceptance

- All host unit tests pass.
- API signatures stable; no crashes on edge shapes (rot_dim=0, D=head_dim, K-split tile > K).
- Fallback to torch path retained for unsupported shapes/dtypes.
