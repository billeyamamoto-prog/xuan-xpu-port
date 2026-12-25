# xpu-audio-vae-encode — MiniMaxAudioVAE DAC Encoder for Intel XPU

Standalone audio VAE ENCODE (companion to xpu-av-vd item 27 decode):
waveform [B, S=2, T] → DAC encoder (conv1d downsample + AMPBlock residual +
RVQ quantizer + AttnProjection + latent norm) → audio latent
[B, latent_channels, 2, Ta]. Round-trips with xpu-av-vd
`AudioVaeXpu::decode()`.

## What this provides
- `AudioVaeEncoderXpu`: probe → plan_device_bytes → stage → encode → release
- Explicit worst-case workspace/buffer bounds (`encode_workspace_bounds` /
  `check_workspace_bounds`) — prevents the OOB / xe ccs engine reset from an
  undersized up buffer
- Host C++20 reference + SYCL kernel prototypes (scalar correctness-first)
- stdlib-only Python reference (`python/audio_vae_encode_ref.py`)
- Host unit tests focused on bounds safety

## Build status
**NOT compiled here** — this environment has no DPC++ compiler / Arc B70.
Host C++20 reference + bounds computation compile standalone with
`g++ -std=c++20`. SYCL device kernels are stubs structured for fill-in on B70.

See BUILD.md for host + SYCL build instructions.

## Safety rules
- Kernels see device pointers only
- Weights copied once via pinned staging
- Single kernel launch ≤ 98,304 work-items
- No weight overcommit
- Independent module (`xpu-audio-vae-encode/` only); existing `xpu/` paths untouched

## Verification
Host unit tests (no B70 needed):

```bash
./xpu_audio_vae_encode_test
```

Python reference:

```bash
python3 python/audio_vae_encode_ref.py
```

On B70, build SYCL targets (BUILD.md §2) and run device tests vs ComfyUI/torch
audio VAE gold latent (relL2 ≤ 1e-2 / 1.5e-2, no OOB, no overcommit).

## Version
xpu-audio-vae-encode v1.0.0 (2026-12-23)
