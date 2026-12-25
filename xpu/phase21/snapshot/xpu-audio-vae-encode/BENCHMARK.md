# Benchmark / verification plan — xpu-audio-vae-encode

Run host unit tests (compile/run anywhere, no B70):

```bash
./xpu_audio_vae_encode_test
```

## Host unit tests (C++20)

| Test | What it checks |
|------|----------------|
| `encode_workspace_bounds` shape | per-slice bytes correct; 256-byte aligned; ordered non-overlapping |
| `check_workspace_bounds` safety | fits exactly/with slack; rejects undersized, out-of-bounds, overlapping slices |
| Frame length | `Ta = ceil(T / hop)` |
| Worst-case stage | stage 0 (full-res) dominates final stage; ping-pong buffers ≥ stage0 bytes |
| Reference encode shape | output [B, C, S, Ta] correct; reshape correct |
| Version string | non-empty |

## Python reference (stdlib only)

```bash
python3 xpu-audio-vae-encode/python/audio_vae_encode_ref.py
```

Smoke test with a tiny config verifies `Ta = ceil(T/hop)`.

## B70 device tests (declared, skipped off-B70)

### Configs
- Audio VAE encode: T_samples = 160000/320000/1,280,000 (5/10/40s @32kHz), batch=1, stereo=2, hop=800 → Ta=200/400/1600
- latent_channels=32, latent_dim=2048, num_downsamples=7, rates product=800

### Metrics (vs ComfyUI/torch audio VAE gold latent)
| Metric | Target |
|--------|--------|
| latent relL2 vs gold | ≤ 1e-2 (tight) / ≤ 1.5e-2 (loose) |
| Encode → decode round-trip waveform relL2 | ≤ 1.5e-2 |
| XMX conv1d/snake vs scalar relL2 | < 1e-3 (within numerical noise) |
| XMX conv1d time vs scalar conv1d time | expect ≥ 2x speedup on B70 |
| Zero NaN/Inf | none |
| Wall time per encode (ms) | B70 benchmark (TBD) |
| VRAM peak vs budget (32 GiB) | < budget, no overcommit |

### XMX fast-path checks (when `cfg.use_xmx = true`)
- conv1d/snake ops delegate to XmxKernels (`conv1d_bf16`, `snake_bf16`)
- FP32↔bf16 conversion at XMX boundary doesn't introduce relL2 > 1e-3
- Fallback to scalar SYCL on any XMX error (no silent failures)

### Safety-rule checks
- `check_workspace_bounds` passes before every encode (no `xe ccs engine reset`)
- Single kernel launch ≤ 98,304 work-items (SYCL profiler)
- Device pointers only in kernels (no host pointers)
- Single device weight copy via pinned staging; no per-step realloc
- No weight overcommit (single pre-allocated buffer + sub-allocation)

## Acceptance
- All host unit tests pass.
- B70 device tests meet relL2 / no-OOB / no-overcommit when ported.
- Encoder round-trips with xpu-av-vd item 27 decode (encode→decode→compare to input).
