# Benchmark plan — fusion kernels (Intel XPU)

Run on B70 (Arc Pro B70 32GB, oneAPI DPC++ 2026.2). Gold: your existing per-op
launchers (GEMM, residual add, SwiGLU, ConvRot+quant, down_proj) and ComfyUI
gold numerics.

## Configs
- MLP: hidden=3072, ffn=8192/12288, M (tokens) = 256/1024/4096/16384
- GEMM+residual: M=256/4096, N=hidden, K=hidden (int8 act × int8 weight via XMX `gemm_int8_bf16_out`)
- Gated residual: S=4096/16384, K=hidden
- bf16 storage, f32 accumulation

## Metrics
- Wall time per op (ms) and per 50-layer DiT step (s)
- Effective TOPS on fused GEMM / MLP
- Kernel launch count per layer (target: −4 to −6 vs per-op launchers)
- relL2 vs dense per layer (target ≤ 3e-3) and full video PSNR vs ComfyUI gold
- VRAM peak (fused_mlp_workspace_bytes estimate vs actual)

## Procedure
1. Baseline: time current per-op launchers (3 repeats).
2. Build prototype, run same shapes, record metrics; sweep block size.
3. If step time ≤ 20s and relL2 ≤ 3e-3, integrate behind `use_fusion` flag;
   keep dense/p10 fallback.
4. Build XMX fast path (`-DXPU_USE_XMX_KERNELS`, xpu-xmx-kernels sibling), run
   same shapes with `cfg.use_xmx = true`, record:
   - XMX int8 GEMM (`gemm_int8_bf16_out`) time vs scalar GEMM time (expect ≥ 2x speedup on B70)
   - XMX down_proj GEMM time vs scalar GEMM time (expect ≥ 2x speedup on B70)
   - XMX RMSNorm time vs scalar RMSNorm time
   - XMX relL2 vs scalar relL2 (should match within numerical noise)
   - XMX VRAM peak vs scalar (should be equal or lower)
5. If XMX fails or relL2 > 3e-3, dispatcher transparently falls back to scalar.

## Acceptance (from handoff)
- 50-layer DiT step at S=37,740 ≤ ~20s/step (currently 27s/step), no numerical
  regression (relL2 ≤ 3e-3 per layer)
- Kernel launch ≤ 98,304 work-items; device pointers only; single device weight
  copy; no overcommit
- XMX fast path: relL2 ≤ 3e-3 per layer (within numerical noise of scalar),
  down_proj GEMM ≥ 2x speedup on B70
