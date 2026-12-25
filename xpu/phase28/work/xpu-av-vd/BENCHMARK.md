# Benchmark plan — audio VAE + video VAE decoder (XPU)

Run on B70 (Arc Pro B70 32GB, oneAPI 2026.2). Gold: ComfyUI/torch audio VAE +
video VAE decoder (owner venv, read-only).

## Audio VAE decode
- Configs: latent_frames 64/256/1024, batch 1, stereo 2, hop 800
- Metrics: wall time per decode (ms), VRAM peak, waveform relL2 vs ComfyUI gold
  (target ≤ 1.5e-2, matching your earlier audio baseline), listen check
- Procedure: run xuan audio_vae decode_gpu equivalent on XPU, compare sample-by-sample

## Video VAE decoder
- Configs: S = 1,024 / 4,096 / 11,221 / 37,740 (1344×768 124f), tile latent grid
  (e.g. 48×48 latent tiles), D=3072, 36 layers
- Metrics: wall time per chunk / per 39f video, VRAM peak, pixel relL2 vs ComfyUI
  gold (target ≤ 3e-3), PSNR vs decode
- Procedure: feed gold latents into XPU decoder, compare to ComfyUI decoded mp4

## Acceptance
- Audio waveform relL2 ≤ 1.5e-2 vs gold; video pixel relL2 ≤ 3e-3 per chunk
- No NaN (online softmax in attention)
- Single kernel ≤ 98,304 work-items; device pointers only; single device weight copy
- VRAM within B70 32 GB (plan_device_bytes estimate vs actual)
