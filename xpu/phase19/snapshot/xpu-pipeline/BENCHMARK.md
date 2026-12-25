# Benchmark plan — standalone XPU pipeline (B70)

Run on B70 (Arc Pro B70 32GB, oneAPI DPC++ 2026.2). Gold: ComfyUI/torch
TE/VAE/DiT (owner venv, read-only) for the same prompt + seed.

## Configs
- Modes: T2VA / FL2VA / Ref2VA / H3Image
- Sizes: 544p (S=37,740) and 1088p two-pass (S=149,184 / 219,536 latent)
- Frames: 39 / 243 / 362
- topk: 0.10 / 0.20; two-pass on/off; fusion on/off

## Metrics
- Wall time per stage (A/B1/C/B2/D) and per 39f / 124f video
- VRAM peak (sum of plan_device_bytes() vs actual; B70 32 GB budget < 29 GiB
  for Stage A as in xuan PHASE2_CONTRACT)
- relL2 vs ComfyUI gold per stage (target: TE/VAE ≤ 1.5e-2, DiT ≤ 5e-3)
- Kernel launch count per step (fusion target: −4 to −6 vs per-op launchers)
- NaN count (target zero)
- End-to-end MP4 vs ComfyUI gold: PSNR / relL2

## Acceptance (from handoff)
- T2VA 544p 39f end-to-end runs without ComfyUI/torch at runtime
- Two-pass 1088p 124f wall time competitive with xuan README
  (10.1s/243f @147k, 15.1s/362f @219k class)
- relL2 vs gold within per-module budgets; no NaN
- Single kernel ≤ 98,304 work-items; device pointers only; pinned staging for
  H2D; no weight overcommit

## Procedure
1. Build host skeleton (g++), verify configure/prepare/run/release flow with
   stubs (all return "not implemented" — expected).
2. On B70, link real module prototypes one at a time; verify each against
   ComfyUI gold before enabling the next.
3. Run full pipeline at the configs above; record stage times and relL2.
4. If all acceptance criteria met, retire the ComfyUI/torch dependency for
   this prompt class; keep fallback for unsupported shapes.
