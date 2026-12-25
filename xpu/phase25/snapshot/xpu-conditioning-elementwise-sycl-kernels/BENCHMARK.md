# Benchmark / verification plan — conditioning + elementwise SYCL kernels (XPU)

Run host unit tests (compile/run anywhere, no B70):

```bash
./xpu_conditioning_elementwise_sycl_kernels_test
```

## Host unit tests (C++20)

| Test | What it checks |
|------|----------------|
| bf16 RNE | ties-to-even (0.5→0, 1.5→2, 2.5→2, 3.5→4) |
| RMSNorm | vs FP32 reference, relL2 < 1e-3 |
| QK RMSNorm+RoPE | vs item 40 reference, max abs diff < 2e-3 |
| SwiGLU | vs f32 reference, relL2 < 1e-3 |
| Residual add | vs f32, max abs diff < 2e-4 |
| Gated residual | vs f32, max abs diff < 2e-4 |
| bf16 GEMM | vs reference, relL2 < 1e-3 |
| ConditionProj | vs reference, relL2 < 1e-3 |

## B70 device tests (declared, skipped off-B70)

### Configs
- ConditionProj: L=128/256/512, text_dim=5120 → hidden=5376
- TokenRefiner: L=256, 2 layers, hidden=5376, inner=56×128=7168
- PatchEmbed video: T=31, H=128, W=72 (544p), C=24 → n_tok tokens, patch_dim=96 → hidden
- PatchEmbed audio: Ta=1000, C=32, ch=2 → n_tok=2000 → hidden
- QK RMSNorm+RoPE: S=4096/16384, H=56, D=128, rot_dim=96
- AdaLN pruned GEMV: M=1, in_dim≤64, out=2×hidden×n_mod
- Elementwise RMSNorm/SwiGLU/residual/GEMM: various M/N/K

### Metrics (per module, vs ComfyUI/torch bf16 gold)
| Module | relL2 budget | max abs diff | Speedup target vs scalar |
|--------|-------------|-------------|--------------------------|
| ConditionProj | ≤ 3e-3 | ≤ 2e-3 | ≥ 10× |
| TokenRefiner | ≤ 2e-3 per layer | — | ≥ 5× |
| PatchEmbed | ≤ 3e-3 | ≤ 2e-3 | ≥ 10× |
| AdaLN GEMV | ≤ 3e-3 | ≤ 2e-3 | ≥ 5× |
| QK RMSNorm+RoPE | — | ≤ 2e-3 | ≥ 5× |
| Elementwise RMSNorm/SwiGLU/residual | ≤ 1e-3 | ≤ 2e-4 | ≥ 5× |
| Elementwise GEMM | ≤ 1e-3 | ≤ 2e-3 | ≥ 10× |

### Safety-rule checks
- Single kernel launch ≤ 98,304 work-items (SYCL profiler / kernel inspector)
- Device pointers only in kernels (no host pointers)
- Single device weight copy via pinned staging; no per-step realloc
- No weight overcommit (StaticArena/VMM pre-allocation)
- No NaN/Inf in any output

## Acceptance
- All host unit tests pass.
- All B70 device tests meet relL2 / max-abs-diff budgets and speedup targets.
- Fallback to scalar path (items 40/44) retained for unsupported shapes/dtypes.
