# Benchmark / verification plan — xpu-video-vae-encode

Run on B70 (Arc Pro B70 32GB, oneAPI DPC++ 2026.2 / oneDNN 2026.1). Gold: ComfyUI/torch
MiniMax-H3 video VAE encoder (owner venv, read-only).

## Host unit tests (no GPU)

Pure C++17 planners (`src/enc_planners.cpp`) compile and run with any C++17 compiler:

```bash
g++ -O2 -std=c++17 -I include -I src \
    src/enc_planners.cpp \
    -o enc_planners_test
# (Add a main() that exercises plan_tile_axis / plan_tile_grid / plan_temporal_chunks)
```

## B70 device tests

### Configs
- Single-frame: T=1, 512×768 and 1344×768 (target relL2 ≤ 1e-4 f32 vs ComfyUI `encode()`)
- Multi-frame: 39f 512×768, 17k+5 ref; full clip latent vs ComfyUI gold (≤ ~3e-3 per layer)
- Full video: 1344×768 124f (563–589 s, VRAM 8.2–8.4 GiB)

### Metrics (vs ComfyUI/torch gold)
| Metric | Target |
|--------|--------|
| Single-frame latent relL2 | ≤ 1e-4 (f32) |
| Per-layer relL2 | ≤ 3e-3 (none > 5e-3) |
| Full-clip latent relL2 | 5.68e-5 – 7.09e-5 (1344×768 124f) |
| End-to-end video | interframe |dx| vs ComfyUI decode |
| VRAM peak | 8.2–8.4 GiB (124f), < 32 GiB budget |
| Single kernel launch | ≤ 98,304 work-items (SYCL profiler) |

### oneDNN conv3d fast path checks (when `-DXPU_VAE_USE_ONEDNN=ON`)
- oneDNN conv3d vs scalar SYCL relL2 < 1e-3
- oneDNN conv3d time vs scalar conv3d time (expect ≥ 2× speedup on B70)
- Fallback to scalar SYCL on oneDNN error (no silent failures)

### XMX conv3d fast path checks (when `-DXPU_USE_XMX_KERNELS=ON`)
- XMX conv3d vs scalar relL2 < 1e-3 (bf16 boundary conversion)
- XMX conv3d time vs scalar conv3d time (expect ≥ 2× speedup on B70)

### Safety-rule checks
- `stage()` pinned-staging upload completes before any kernel (event chaining + wait)
- Device pointers only in kernels (no host pointers dereferenced)
- Single device weight copy via pinned staging; no per-step realloc
- No weight overcommit (plan_memory_bytes within budget)
- No NaN/Inf in any output

## Acceptance
- Single-frame relL2 ≤ 1e-4; multi-frame full-clip relL2 ≤ ~3e-3 per layer
- oneDNN / XMX fast paths within numerical noise of scalar SYCL
- B70 device tests meet relL2 / latency / VRAM budgets when ported
