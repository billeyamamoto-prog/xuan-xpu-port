# Benchmark / verification plan — AddGuide/reinject SYCL kernels (XPU)

Run host unit tests (compile/run anywhere, no B70):

```bash
./xpu_addguide_reinject_sycl_kernels_test
```

## Host unit tests (C++20)

| Test | What it checks |
|------|----------------|
| sample_ref_video | 17k+5 family (5/22/39/…/124/243/362), latent_t |
| mask row values | 2x2 patch amax + ceil(m*256)/256, threshold detection |
| reinject step video | mask==0 anchor, mask==1 keep model output |
| reinject step audio | mask==0 anchor, mask==1 keep model output |

## B70 device tests (declared, skipped off-B70)

### Configs
- Video denoise mask: S=37,740 (544p latent 31×24×48) and S=149,184 (1088p)
- Audio denoise mask: Ta=latent audio frames
- AddGuide keyframes: multi-frame, negative frame_idx, timeline offset

### Metrics (bit-exact vs ComfyUI samplers.py + scale_latent_inpaint)
| Operation | Target |
|-----------|--------|
| mask==0 rows | clean latent anchor (bit-exact) |
| mask==1 rows | model output preserved (bit-exact) |
| No NaN/Inf | introduced in any output |
| Reinject per-step | ≥ 5× speedup vs scalar, overhead ≪ DiT step |

### Safety-rule checks
- Single kernel launch ≤ 98,304 work-items (SYCL profiler / kernel inspector)
- Device pointers only in kernels (no host pointers)
- Single state allocation via pinned staging; no per-step realloc
- No weight overmatch (reinject state allocated once, reused every step)

## Acceptance
- All host unit tests pass (bit-exact mask/reinject semantics).
- All B70 device tests meet bit-exactness vs ComfyUI samplers.py + scale_latent_inpaint.
- Fallback to scalar path (item 25/33) retained for unsupported shapes/dtypes.
