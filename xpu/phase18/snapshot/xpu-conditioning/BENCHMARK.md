# Benchmark / verification plan — exact-bf16 conditioning (XPU)

Run on B70 (Arc Pro B70 32GB, oneAPI DPC++ 2026.2). Gold: ComfyUI/torch bf16
conditioning (owner venv, read-only). Host C++20 reference tests run anywhere.

## Host unit tests (compile anywhere, run now)

```bash
./xpu_conditioning_test
```

Validates:
- bf16 RNE at exact boundaries (0.5, 1.5, 2.5, 3.5 -> round-to-even)
- GEMM FP32 accumulation + f32 fused bias + bf16 RNE output vs reference
- RMSNorm bf16 vs reference (relL2 < 1e-3)
- QK RMSNorm + split-half RoPE vs manual reference (max abs diff < 2e-3)
- ConditionProj vs reference (relL2 < 1e-3)

## B70 device tests

### Configs
- ConditionProj: L = 128/256/512, text_dim=5120 -> hidden=5376
- TokenRefiner: L=256, 2 layers, hidden=5376, inner=56*128=7168
- PatchEmbed video: T=31, H=128, W=72 (544p), C=24 -> n_tok tokens, patch_dim=96 -> hidden
- PatchEmbed audio: Ta=1000, C=32, ch=2 -> n_tok=2000 -> hidden
- QK RMSNorm+RoPE: S=4096/16384, H=56, D=128, rot_dim=96
- AdaLN pruned GEMV: M=1, in_dim<=64, out=2*hidden*n_mod

### Metrics (per module, vs ComfyUI gold)
| Module | Metric | Target |
|--------|--------|--------|
| ConditionProj | relL2 per row | <= 1e-3 |
| TokenRefiner | relL2 per layer | <= 2e-3 |
| PatchEmbed (video/audio) | relL2 | <= 1e-3 |
| AdaLN mod tables | relL2 | <= 2e-3 |
| QK RMSNorm+RoPE | max abs diff | <= 2e-3 |
| Full conditioning | relL2 vs cond_in.safetensors gold | <= 3e-3 |

### Safety-rule checks
- Single kernel launch <= 98,304 work-items (verify via SYCL profiler / kernel inspector)
- Device pointers only in kernels (no host pointers)
- Single device weight copy via pinned staging (no per-step realloc)
- No weight overcommit (StaticArena pre-allocates all weights)
- No NaN/Inf in any conditioning output

### Acceptance
- All host unit tests pass.
- All B70 device tests meet relL2 / max-abs-diff budgets.
- Fallback to ComfyUI/torch conditioning retained for unsupported shapes/dtypes.
