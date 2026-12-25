# Benchmark plan — xpu-vae-perf-opt (VAE performance optimization)

Run on B70 (Arc Pro B70 32GB, oneAPI 2026.2). Compare against Phase 15 baseline
(scalar SYCL, FP32 throughout) and ComfyUI / torch bf16 gold.

## Configs to test

- Shapes: S = 37,740 / 149,163 (video decoder attention), D=128, H=32
- Video VAE: conv3d [1, 24, T, H, W], T=31, H=128, W=224 (544p latent)
- Audio VAE: conv1d [bs, 32, T], RVQ codebook [4, 1024, 512], AttNProjection
- Precision: FP32 (baseline) / BF16 / F16
- XMX on/off per op type (conv3d, conv1d, linear, attention, swiglu)

## Metrics

- Wall time per op (ms) and per layer / per decode
- Effective TOPS on each fast-path kernel (SYCL profiler)
- Kernel launch count per op (design goal: 1 per op; implemented oneDNN
  fast paths: conv/linear = 1 primitive, attention ≈ 3·⌈Sq/BQ⌉·⌈Sk/BK⌉ with
  workspace-adaptive tiles BQ ≤ 512 / BK ≤ 2048 — see NOTES-IMPL.md §2/§3.1)
- relL2 vs ComfyUI / torch bf16 gold (target ≤ 3e-3)
- Max abs diff (target ≤ 2e-3)
- VRAM peak (workspace + activations; B70 32 GB)
- NaN / overflow check (isfinite on all outputs)
- FP32 vs bf16 vs f16 precision sweep

## Acceptance (from handoff)

| Op | relL2 | max abs diff | Speedup target |
|----|-------|-------------|----------------|
| conv3d | ≤ 3e-3 | ≤ 2e-3 | ≥ 10× vs scalar |
| conv1d/transpose | ≤ 3e-3 | ≤ 2e-3 | ≥ 10× vs scalar |
| linear | ≤ 3e-3 | ≤ 2e-3 | ≥ 20× vs scalar |
| attention | ≤ 3e-3 | ≤ 2e-3 | ≥ 30× vs scalar flash |
| SwiGLU FFN | ≤ 3e-3 | ≤ 2e-3 | ≥ 20× vs scalar |
| RVQ | exact int codes | N/A | ≥ 10× vs scalar |

End-to-end:
- 39f video VAE decode ≤ 60 s (Phase 15: 366 s); relL2 vs gold ≤ 3e-3
- 124f video VAE decode ≤ 8 min (Phase 15: 2988 s)
- No regression on cfg=1.0 / audio-locked path (unrelated, ensure no shared state)
- Single kernel ≤ 98,304 work-items; device pointers only; workspace bounds checked

## Procedure

1. Baseline: time Phase 15 scalar VAE decode at 39f / 124f (3 repeats).
2. Build xpu-vae-perf-opt SYCL target on B70, run same shapes, record metrics.
3. Sweep precision (FP32 → BF16 → F16) and XMX on/off per op; report relL2 vs
   ratio curve and speedup curve.
4. If all ops meet relL2 ≤ 3e-3 and speedup targets, integrate into
   xpu-av-vd / xpu-video-vae-encode / xpu-audio-vae-encode behind
   `use_xmx_*` flags; keep scalar fallback.
5. Verify no NaN/overflow on full 39f / 124f decode; isfinite on all outputs.
