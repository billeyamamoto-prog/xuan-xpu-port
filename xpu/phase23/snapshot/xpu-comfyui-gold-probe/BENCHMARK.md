# Benchmark plan — xpu-comfyui-gold-probe

Run on B70 (Arc Pro B70 32GB, oneAPI DPC++ 2026.2) with ComfyUI + public
MiniMax-H3 weights in the owner venv. Gold: ComfyUI/torch reference (read-only).

## Probe capture benchmarks

### Per-module capture time
- Configs: Qwen3-VL TE (seq 128/1024/6144), video VAE (17f 544p), audio VAE
  (Ta 256/1024), DiT (S=1024), sampler (10 steps)
- Metrics: wall time per module capture (ms), VRAM peak, number of hooks fired
- Procedure: run gold_probe.py with `--modules <one>`; time the forward pass
- Acceptance: capture adds < 20% overhead vs bare ComfyUI forward; no OOM at
  worst-case config

### Activation volume
- Configs: same as above
- Metrics: captured npz size (MB), per-tensor element count
- Acceptance: total captured < 2 GB for full model; per-module npz readable by
  parity_export.py

## Parity benchmarks

### relL2 / maxdiff vs ComfyUI gold
- Configs: Qwen3-VL TE text_embeds (relL2 ≤ 1e-2, bf16), video VAE latent
  (relL2 ≤ 3e-3), audio VAE waveform (relL2 ≤ 1.5e-2), DiT attention output
  (relL2 ≤ 3e-3), sampler sigmas (exact match)
- Metrics: relL2, max abs diff, shape/dtype match, NaN count
- Acceptance: all within budget; parity_export.py exit code 0

## Acceptance (all modules)
- probe: status PASS or SKIP (with reason); never crashes on missing dep
- captured npz loads in parity_export.py; shape/dtype/NaN checks pass
- parity report JSON matches parity_check.py schema
- No vendor/owner environment modification (read-only hooks)
