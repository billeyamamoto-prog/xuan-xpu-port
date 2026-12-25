# Benchmark / verification plan — LoRA fold + Stage C SYCL kernels (XPU)

Run host unit tests (compile/run anywhere, no B70):

```bash
./xpu_lora_upscale_sycl_kernels_test
```

## Host unit tests (C++20)

| Test | What it checks |
|------|----------------|
| bf16 RNE | ties-to-even (0.5→0, 1.5→2, 2.5→2, 3.5→4) |
| Hadamard ConvRot | T·T = identity (round-trip) |
| LoRA fold end-to-end | vs CPU reference, INT8 diff ≤ 2 (quant tolerance) |
| strength==0 | short-circuits, no crash / null deref |
| Stage C slab plan | covers [0,T) contiguously with halo, no gaps |
| Stage C upscale | produces non-zero output, no crash |

## B70 device tests (declared, skipped off-B70)

### Configs
- LoRA fold: 50 layers × 4 projections (200 matrices), rank 8/16/32/64,
  strength 0.0/0.5/1.0, turbo 4-step.
- Stage C: latent [1, 24, 31, 68, 120] (544p) → [1, 24, 31, 136, 240] (1088p),
  slab_frames=16, halo=1.

### Metrics (per module, vs ComfyUI/torch bf16 gold)
| Module | relL2 budget | max abs diff | Speedup target vs scalar |
|--------|-------------|-------------|--------------------------|
| LoRA fold | ≤ 3e-3 per layer | ≤ 2 (INT8 quant) | ≥ 5× vs scalar fold |
| Stage C conv3d | ≤ 3e-3 | ≤ 2e-3 | ≥ 10× vs scalar |
| Stage C full clip | ≤ 3e-3 | ≤ 2e-3 | ≥ 5× vs scalar |
| Stage C slab edge | no visible seam (dedup verified) | — | — |

### Safety-rule checks
- Single kernel launch ≤ 98,304 work-items (SYCL profiler / kernel inspector)
- Device pointers only in kernels (no host pointers)
- Single device weight copy via pinned staging; no per-step realloc
- No weight overcommit (StaticArena/VMM pre-allocation)
- No NaN/Inf in any output

## Acceptance
- All host unit tests pass.
- All B70 device tests meet relL2 / max-abs-diff budgets and speedup targets.
- Fallback to scalar path (item 37) retained for unsupported shapes/dtypes.
