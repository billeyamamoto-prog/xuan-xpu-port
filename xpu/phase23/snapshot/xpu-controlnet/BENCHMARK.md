# Benchmark / verification plan — ControlNet / control hint (XPU)

Run host unit tests (compile/run anywhere, no B70):

```bash
./xpu_controlnet_test
```

## Host unit tests (C++20)

| Test | What it checks |
|------|----------------|
| percent_to_h3_sigma | pct=0->1.0, pct=1->0.0, shift=1.0 linear, monotonic decreasing |
| compute_controlnet_active_steps | strength=0->none, start=0/end=1->all, start=end->none, start>end->none |
| parse_request | valid request parsed, strength>1 rejected, start>end rejected, no hint rejected, inpaint without mask rejected |
| build_active_schedule + strength_at_step | active steps size=20, at least one active, strength_at_step correct |
| compute_hint_video_size | 4096x2160->valid x32 dims never upscale, small image not upscaled |
| inject_into_packed_layout | cond_segment_index set, segments size=8, kind_code=1, img_update=0, position_ids multiple of 3, img_pos count=n_tok |

## Cross-validation vs ComfyUI ControlNet gold (owner venv, read-only)

- Control hint latent vs ComfyUI control hint latent: relL2 ≤ 3e-3
- Active-step schedule vs ComfyUI ControlNet active steps: bit-exact
- Controlled generation vs ComfyUI ControlNet output: relL2 ≤ 3e-3 (depends on underlying DiT fidelity)

## Acceptance

- All host unit tests pass.
- API signatures stable; ControlNet disabled (strength=0) is a no-op.
- Fallback to no-control path retained.
- No B70 required for control hint injection (host-side conditioning).
