# Benchmark plan — XPU bf16 flash attention (Ref2VA)

Run on B70 (Arc Pro B70 32GB, oneAPI DPC++ 2026.2). Gold: torch SDPA bf16 (owner venv,
read-only) and ComfyUI full Ref2VA video.

## Configs
- S = 1,024 / 4,096 / 11,221 / 37,740 ; D = 128 ; H = 32
- bf16 Q/K/V, f32 softmax & accum, bf16 output
- causal = true (DiT self-attention)

## Metrics
- Wall time per attention call (ms) and per 50-layer DiT forward (s)
- relL2 vs torch SDPA bf16 per call (target <= 4e-3, copper <= 2e-3)
- relL2 vs f16 omni sidecar (expect clear improvement, ~8e-3 -> ~3e-3)
- NaN count (target zero)
- VRAM peak (bf16_flash_workspace_bytes estimate vs actual)

## Procedure
1. Baseline: time current f16 omni sidecar + dense_fast v1 at S=11,221 (3 repeats).
2. Build prototype (scalar SYCL), run same S, record metrics; sweep block_q (64/128).
3. If relL2 <= 4e-3 and forward < 255 s, integrate behind the attention dispatcher;
   keep dense fallback.
4. Build XMX fast path (-DXPU_USE_XMX_KERNELS, xpu-xmx-kernels sibling), run same
   S with cfg.use_xmx = true, record:
   - XMX forward time vs scalar SYCL forward time (expect >= 2x speedup on B70)
   - XMX relL2 vs scalar SYCL relL2 (should match within numerical noise)
   - XMX VRAM peak vs scalar (should be equal or lower due to SLM reuse)
5. If XMX fails or relL2 > 4e-3, dispatcher transparently falls back to scalar.

## Acceptance (from handoff)
- S=11,221 forward time < 255 s (dense_fast v1); goal < 60 s
- Zero NaN at S=11,221
- Single kernel <= 98,304 work-items; device pointers only; pinned staging for H2D
- XMX fast path: relL2 <= 4e-3, zero NaN, forward time < scalar path
