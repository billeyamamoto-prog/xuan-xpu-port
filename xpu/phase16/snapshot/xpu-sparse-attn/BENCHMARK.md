# Benchmark plan — XPU block-sparse attention

Run on B70 (Arc Pro B70 32GB, oneAPI 2026.2). Compare against your existing
dense omni lgrf_sdp sidecar and the current sparse prototype.

## Configs to test
- Shapes: S = 884 / 4,838 / 37,740 (and larger if you have), D=128, H=32
- topk_ratio: 0.05 / 0.10 / 0.20 (Spark-H3 reports 10% → 2.49× DiT, 24.81 dB PSNR; 20% → 26.76 dB, 2.26×)
- block: 64 (xuan) and 128 (ablation)
- dense omni sidecar as baseline (you reported ~120 TOPS)

## Metrics
- Wall time per layer (ms) and per 50-layer DiT chain
- Effective TOPS on the sparse kernel
- Kernel launch count per layer (target ≤ 2: prep + fused; vs your current ~33k sidecar calls)
- relL2 vs dense attention output per layer (target ≤ 5e-3)
- Full-video PSNR / relL2 vs ComfyUI gold decode (target ≥ 24 dB at ratio 0.10)
- VRAM peak (workspace + activations; B70 32 GB)

## Acceptance (from handoff)
- Sparse wall time at S=37,740 ≤ dense (0.50 s); goal ≤ 250 ms/layer
- relL2 vs dense ≤ 5e-3 per layer; chain hidden ≤ ~0.02
- No regression on audio / unchanged dense path
- Single kernel ≤ 98,304 work-items; device pointers only in kernels

## Procedure
1. Baseline: time your current dense + sparse at the three S values (3 repeats).
2. Build the prototype, run same shapes, record the metrics above.
3. Sweep topk_ratio to find the quality/speed knee; report relL2 vs ratio curve.
4. If sparse ≥ 2× dense at S=37,740 with relL2 ≤ 5e-3, integrate into the port
   behind the sparse/dense dispatcher; keep dense fallback.
