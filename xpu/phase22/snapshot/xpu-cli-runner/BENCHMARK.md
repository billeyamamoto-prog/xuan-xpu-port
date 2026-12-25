# Benchmark / verification plan — xpu-cli-runner

Run host unit tests (compile/run anywhere, no B70):

```bash
./xpu_cli_runner_test
```

## Host unit tests (C++20)

| Test | What it checks |
|------|----------------|
| CLI argument parsing | minimal valid args; missing required fields rejected; all optional flags parsed |
| Frame snapping | `--frames` snaps to 17k+5 series (100→107, 124→124) |
| VRAM estimate | default 32768 MiB; custom budget respected |
| Runner init/run/cleanup (host stub) | init succeeds; run reaches device boundary ("needs B70/SYCL"); cleanup no crash |
| Timeout handling | run with short timeout does not crash |

## CLI smoke tests (host stub mode)

```bash
# Minimal run — validates orchestration flow up to device boundary
./xpu_cli_runner --model-dir ./weights --prompt "a video of a cat" \
  --steps 20 --output /tmp/out.mp4

# With ref media + AddGuide + ControlNet
./xpu_cli_runner --model-dir ./weights --prompt "a video of a cat" \
  --ref-image ./ref/cat.jpg --ref-video ./ref/clip.mp4 --ref-audio ./ref/audio.wav \
  --addguide-frame-idx 7 --addguide-audio-guide 50 \
  --controlnet-hint ./ref/hint.png --controlnet-scale 0.75 \
  --steps 30 --output /tmp/out.mp4 --audio-output /tmp/out.wav

# Two-pass 1088p
./xpu_cli_runner --model-dir ./weights --prompt "a video of a cat" \
  --two-pass --1088p --steps 20 --output /tmp/out_1088p.mp4

# With timeout
./xpu_cli_runner --model-dir ./weights --prompt "a video of a cat" \
  --timeout 60 --output /tmp/out.mp4
```

Expected on host stub: exit code 0, stderr shows "[error] ...needs B70/SYCL...",
stdout shows "[timings]" and "[vram]" lines.

## B70 device tests (declared, skipped off-B70)

### Configs
- MLP/hidden=5376, ffn=14336, frames=124/249, width=1344/1920, height=768/1088
- Two-pass: pass1 544p (steps=20), pass2 1088p (steps=4, denoise=0.5)
- Sampler: Euler, steps=20/50, res_multistep on/off

### Metrics (per run, vs ComfyUI/torch bf16 gold)
| Metric | Target |
|--------|--------|
| relL2 video vs gold | ≤ 3e-3 |
| relL2 audio vs gold | ≤ 3e-3 |
| Total wall time (50-layer DiT, S=37,740) | ≤ ~20s/step |
| VRAM peak vs budget (32 GiB) | < budget, no overcommit |
| Single kernel launch | ≤ 98,304 work-items (SYCL profiler) |
| Timeout accuracy | error within `--timeout SEC` ± 1s |

### Safety-rule checks
- Device pointers only in kernels (no host pointers)
- Single device weight copy via pinned staging; no per-step realloc
- No weight overcommit (VMM pre-allocation + sub-allocation)
- No NaN/Inf in any output

## Acceptance
- All host unit tests pass.
- CLI smoke tests complete without crash on host stub mode.
- B70 device tests meet relL2 / latency / VRAM budgets when ported.
- Fallback to ComfyUI/torch retained via `--allow-fallback` for unsupported paths.
