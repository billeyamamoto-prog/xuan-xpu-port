# Phase 23 patches

Baseline = `xpu/phase22/snapshot/xpu-vae-perf-opt/src/vae_perf_opt.cpp`.

| patch | what |
|---|---|
| `p23_vpo_gpu_smoke_fixes.patch` | 3 fast-path fixes found by the phase-23 GPU small-shape smoke: ① conv_transpose1d dst descriptor strides `{2,1}` → `{2,oL}` (wrong results, relL2 1.24 → 2.3e-3); ② attn_projection bias descriptor must be per-channel `{M,1}` strides `{1,0}` → `gemm_impl(..., bias_over_m=true)` (wrong bias + OOB read of `bias[C]`, relL2 0.58 → 0); ③ the USM pointer list must not contain a null bias slot → reorder `{a,b,dst,bias}` in conv3d / conv1d / conv_transpose1d / gemm_impl so `bias==nullptr` no longer fails the device-pointer check (previously every bias-less fast path silently fell back to scalar). |

Apply (against a copy of `xpu/phase22/snapshot`):

```bash
cd <copy-of-phase22-snapshot>
git apply -p1 /path/to/xpu/phase23/patches/p23_vpo_gpu_smoke_fixes.patch
cmp xpu-vae-perf-opt/src/vae_perf_opt.cpp <B70 /tmp/xuan-xpu-p23/xpu-vae-perf-opt/src/vae_perf_opt.cpp>
```

Verified: `git apply -p1` OK; the result is byte-exact with the B70 working copy
(`xpu/phase23/snapshot/` = phase22 snapshot + this patch).

No other phase-23 source changes (the smoke driver / probes are in
`samples/p23_gpu_vae/scripts/`, not part of the snapshot).
