# Benchmark plan — XPU block-sparse attention (XMX redesign)

Run on B70 (Arc Pro B70 32GB, oneAPI 2026.2). Compare against your existing
dense omni lgrf_sdp sidecar and the previous sparse prototype.

## Configs to test

- Shapes: S = 884 / 4,838 / 37,740 / 149,163, D=128, H=32
- topk_ratio: 0.05 / 0.10 / 0.20 (Spark-H3 reports 10% → 2.49× DiT, 24.81 dB PSNR; 20% → 26.76 dB, 2.26×)
- block: 64 (xuan) and 128 (ablation)
- dense omni sidecar as baseline (you reported ~120 TOPS)
- reweight_tail: on/off (Spark-Reweight calibration)

## Metrics

- Wall time per layer (ms) and per 50-layer DiT chain
- Effective TOPS on the sparse kernel
- Kernel launch count per layer (target ≤ 2: prep + fused; vs your current ~33k sidecar calls)
- relL2 vs dense attention output per layer (target ≤ 5e-3)
- Full-video PSNR / relL2 vs ComfyUI gold decode (target ≥ 24 dB at ratio 0.10)
- VRAM peak (workspace + activations; B70 32 GB)
- XMX kernel utilisation (TOPS, via SYCL profiler)

## Acceptance (from handoff)

- Sparse wall time at S=37,740 ≤ dense (0.50 s); goal ≤ 250 ms/layer
- Sparse wall time at S=149,163 measured and reported (no acceptance threshold yet)
- relL2 vs dense ≤ 5e-3 per layer; chain hidden ≤ ~0.02
- No regression on audio / unchanged dense path
- Single kernel ≤ 98,304 work-items; device pointers only in kernels
- XMX path vs scalar fallback: correctness parity (relL2 ≤ 1e-3 between the
  two), speed may differ — bring-up and measurement steps in NOTES-IMPL.md §7

## Procedure

1. Baseline: time your current dense + sparse at the four S values (3 repeats).
2. Build the prototype (`XPU_BUILD_SYCL=ON` on B70), run same shapes, record the metrics above.
3. **Read the instrumentation counters after each run** (Phase 26):
   `SparseAttnStats` at the workspace tail via `sparse_read_stats(q, ws, wsb, &st)`
   — `xmx_blocks` vs `scalar_blocks` (is joint_matrix actually running?),
   `kv_staged` (128 KiB K/V double-buffer active?), `slots_done`, `tail_blocks`.
   Decompose time as fixed = t(r) − marginal×blocks(r), marginal =
   (t(0.20) − t(0.10)) / (59 × 18,880) — see NOTES-IMPL.md §10 for the model
   and go/no-go ladder.
4. Sweep topk_ratio to find the quality/speed knee; report relL2 vs ratio curve.
5. If sparse ≥ dense at S=37,740 with relL2 ≤ 5e-3, integrate into the port
   behind the sparse/dense dispatcher; keep dense fallback.
6. Measure XMX utilisation on the fused kernel; if < 50 TOPS, investigate
   multi-slot batching per WG, 2-block interleaved tiles, or 32-row blocks
   (NOTES-IMPL.md §10.6).
