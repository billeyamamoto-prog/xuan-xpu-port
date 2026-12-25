# Benchmark plan — 長序列 context window / two-pass attention (XPU)

Run on B70 (Arc Pro B70 32GB, oneAPI 2026.2). Gold: your existing dense omni
sidecar + ComfyUI full Ref2VA video.

## Configs
- S = 37,740 (544p) / 112,332 (243f) / 149,184 (124f) / 219,536 (362f)
- D = 128, H = 32, bf16 Q/K/V, f32 softmax & accum, bf16 output
- topk_ratio: 0 / 0.10 / 0.20 (dense / Spark light / Spark)
- sliding_window: off / on (window_frames=8, 16)
- prefix_reuse: on / off

## Metrics
- Wall time per attention call (ms) and per 50-layer DiT step (s)
- Effective TOPS on the attention kernel
- Kernel launch count per step (target ≤ 2: prefix build + fused flash; vs
  per (head, q-block) sidecar thousands)
- relL2 vs dense attention per layer (target ≤ 5e-3) and full video PSNR vs
  ComfyUI gold
- VRAM peak (longctx_workspace_bytes estimate vs actual; B70 32 GB)
- NaN count (target zero)

## Acceptance (from handoff)
- S=149,184 attention ≤ ~100 s/step (dense was 256 s); full step ≤ ~180 s
  (was 293.9 s)
- Zero NaN at S=149,184
- relL2 vs dense ≤ 5e-3 per layer at topk=0.20
- Single kernel ≤ 98,304 work-items; device pointers only; pinned staging

## Procedure
1. Baseline: time current dense sidecar at the four S values (3 repeats).
2. Build prototype, run same S, record metrics; sweep topk_ratio / window.
3. If step time ≤ 180 s and relL2 ≤ 5e-3, integrate behind the attention
   dispatcher; keep dense fallback. Then measure end-to-end two-pass (544p P1 +
   1088p P2 4-step) wall time per 39f/124f video vs xuan README (10.1s/243f,
   15.1s/362f).
4. Build XMX fast path (`-DXPU_USE_XMX_KERNELS`, xpu-xmx-kernels sibling), run
   same S with `cfg.use_xmx = true`, record:
   - XMX forward time vs scalar SYCL forward time (expect ≥ 2× speedup on B70)
   - XMX relL2 vs scalar SYCL relL2 (should match within numerical noise)
   - XMX VRAM peak vs scalar (should be equal or lower due to SLM reuse)
5. If XMX fails or relL2 > 5e-3, dispatcher transparently falls back to scalar.
