# Benchmark / verification plan — XMX/oneDNN fast kernels (XPU)

Run host unit tests (compile/run anywhere, no B70):

```bash
./xpu_xmx_kernels_test
```

## Host unit tests (C++20)

| Test | What it checks |
|------|----------------|
| bf16 RNE | ties-to-even (0.5→0, 1.5→2, 2.5→2, 3.5→4) |
| conv3d bf16 | vs FP32 reference, relL2 < 1e-3 |
| conv1d bf16 | vs FP32 reference, relL2 < 1e-3 |
| snake bf16 | vs FP32 reference, relL2 < 1e-3 |
| gemm_int8_bf16_out | int8 act × int8 weight vs FP32 reference, relL2 < 1e-3 |

## B70 device tests (declared, skipped off-B70)

### Configs
- TE QKV GEMM: S=256, hidden=5376, 3×H×D=21504 (H=56, D=128)
- TE MLP gate/up/down: S=256, hidden=5376, ffn=14336
- Video VAE conv3d: [1, 24, 31, 128, 224] → [1, 24, Cout, ...] kt=3, kh=kw=3
- Audio VAE conv1d: channels=32, T=latent audio
- Attention: Sq=Sk=4096/16384, H=56, D=128, causal

### Metrics (per kernel, vs ComfyUI/torch bf16 gold)
| Kernel | relL2 budget | max abs diff | Speedup target vs scalar |
|--------|-------------|-------------|--------------------------|
| TE QKV/o_proj | ≤ 3e-3 | ≤ 2e-3 | ≥ 20× |
| TE MLP gate/up/down | ≤ 3e-3 | ≤ 2e-3 | ≥ 20× |
| Video VAE conv3d | ≤ 3e-3 | ≤ 2e-3 | ≥ 10× |
| Audio VAE conv1d/transpose | ≤ 3e-3 | ≤ 2e-3 | ≥ 10× |
| Attention | ≤ 3e-3 | ≤ 2e-3 | ≥ 30× |

### Safety-rule checks
- Single kernel launch ≤ 98,304 work-items (SYCL profiler / kernel inspector)
- Device pointers only in kernels (no host pointers)
- Single device weight copy via pinned staging; no per-step realloc
- No weight overcommit (StaticArena/VMM pre-allocation)
- No NaN/Inf in any output

## Acceptance
- All host unit tests pass.
- All B70 device tests meet relL2 / max-abs-diff budgets and speedup targets.
- Fallback to scalar path retained for unsupported shapes/dtypes.
