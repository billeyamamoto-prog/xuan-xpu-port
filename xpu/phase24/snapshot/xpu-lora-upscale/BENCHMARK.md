# Benchmark / verification plan — LoRA / Turbo 4-step + Stage C latent upscale (XPU)

Run on B70 (Arc Pro B70 32GB, oneAPI DPC++ 2026.2). Gold: ComfyUI/torch LoRA
apply + latent upscaler (owner venv, read-only).

## Configs
- LoRA fold: DiT 50 layers x 4 projections (200 matrices), rank 8/16/32/64,
  strength 0.0 / 0.5 / 1.0, turbo 4-step.
- Stage C: latent [1, 24, t, in_h, in_w] -> [1, 24, t, out_h, out_w],
  t = 31/62/124, in 96x54 (544p) -> out 192x108 (1088p), slab_frames = 16.

## Metrics
- LoRA fold wall time (ms) per 200 matrices; relL2 vs ComfyUI gold DiT forward
  after fold (target <= 3e-3 per layer); strength == 0 short-circuit = 0 ms.
- Stage C wall time per clip (124f 1088p); VRAM peak (estimate_vram_budget vs
  actual; < 8 GiB for Stage C); pixel relL2 vs ComfyUI latent upscaler gold
  (target <= 3e-3); seam check across slab boundaries (no visible seam).
- End-to-end two-pass 1088p 124f wall time vs xuan README class
  (10.1s/243f @147k, 15.1s/362f @219k, proportional).

## Acceptance (from handoff)
- LoRA fold + Stage C run without ComfyUI/torch at runtime.
- relL2 vs gold within per-module budgets (<= 3e-3); no NaN.
- Single kernel <= 98,304 work-items; device pointers only; single device weight
  copy; no overcommit; Stage C VRAM < 8 GiB for 124f.

## Procedure
1. Build host skeleton (g++), verify probe/slab-planning with stubs.
2. On B70, link real SYCL device kernels one at a time; verify each against
   ComfyUI gold before enabling the next.
3. Run full two-pass 1088p 124f; record stage times and relL2.
4. If acceptance met, retire ComfyUI/torch dependency for this path; keep
   fallback for unsupported shapes.
