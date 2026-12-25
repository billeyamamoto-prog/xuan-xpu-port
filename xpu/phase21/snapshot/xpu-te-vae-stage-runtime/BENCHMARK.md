# Benchmark plan — xpu-te-vae-stage-runtime (item 60)

Run on B70 (Arc Pro B70 32GB, oneAPI 2026.2). Gold: xuan reference (Apache-2.0)
TE/VAE codecs, ComfyUI/torch where applicable (owner venv, read-only).

## stage() host runtime benchmarks

### Weight staging throughput
- Configs: Qwen3-VL TE (1–50 layers, hidden 2048/4096), video VAE encoder
  (2–4 levels), audio VAE (7 upsample stages), video VAE decoder (36 layers)
- Metrics: wall time per stage() call (ms), pinned staging bytes used, device
  bytes sub-allocated, peak RSS on host
- Procedure: stage each module's weights once, time the `q.wait()` drain
- Acceptance: stage() completes in < 1 s for a full model; one device copy per
  weight tensor (no re-upload between steps)

### Activation workspace layout
- Configs: max_seq_len 512/2048/6144 (TE), tile 256×256 (VAE encoder),
  latent tile 48×48 (VAE decoder)
- Metrics: bytes used vs `plan_device_bytes()`, activation alloc success rate
- Acceptance: total allocated ≤ `plan_device_bytes()`; no OOM for worst-case
  config

## End-to-end encode/decode (via staged weights)

### Qwen3-VL TE encode
- Configs: S = 128/1024/6144, hidden 2048, 50 layers
- Metrics: tokens/sec, VRAM peak, hidden-state relL2 vs ComfyUI gold (target ≤
  1e-2, bf16 accumulation), ConvRot numerics match item 44 exact-bf16
- Acceptance: single kernel ≤ 98,304 work-items; no NaN in attention softmax

### Video VAE encoder encode_video_f32
- Configs: 17-frame clip, 1344×768, tile 256×256, token_drop 3
- Metrics: frames/sec, VRAM peak, latent relL2 vs ComfyUI gold (target ≤ 3e-3)
- Acceptance: temporal chunking + last-frame pad match xuan semantics

### Audio VAE decode
- Configs: latent_frames 64/256/1024, batch 1, stereo 2, hop 800
- Metrics: wall time per decode (ms), waveform relL2 vs gold (target ≤ 1.5e-2)
- Acceptance: no clipping outside [-1,1]

### Video VAE decoder decode_chunk
- Configs: S = 1,024/4,096/11,221/37,740, tile latent grid 48×48, D=3072, 36 layers
- Metrics: wall time per chunk / per 39f video, pixel relL2 vs gold
  (target ≤ 3e-3), PSNR
- Acceptance: 3D RoPE + register tokens match xuan ViT3D decoder

## Acceptance (all modules)
- stage() returns true with all dev_ptr fields non-null after staging
- encode()/decode() return false with "not staged" if stage() not called
- encode()/decode() return false on invalid shape/dtype
- No weight overcommit; VRAM within B70 32 GB
- Single device weight copy per tensor; pinned staging reused across tensors
