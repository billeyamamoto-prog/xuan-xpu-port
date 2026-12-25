# Benchmark / verification plan — ref media preprocessing + prompt tag / vision packaging

Run host unit tests (compile/run anywhere, no B70):

```bash
./xpu_preprocess_test
```

## Host unit tests (C++20)

| Test | What it checks |
|------|----------------|
| compute_ref_image_size | Match/Max downscale, never upscale, ×32 canvas align, invalid-dims error |
| sample_ref_video | 17k+5 family (5/22/39/…/124/243/362), latent_t, qwen 2fps timestamps |
| prep_audio_latent | pad/trim exact lengths, zero-pad silence |
| parse_prompt_tags / validate_prompt_tags | accept valid, reject out-of-range/malformed, dedup+sort, negative ordinals |
| resolve_multimodal_refs + build_packed_layout | 3 refs → 3 blocks; position_ids/segments built; img_update/audio_update flags (0 cond, 1 target); target_origin_t |

## Cross-validation vs ComfyUI / xuan gold (owner venv, read-only)

- `compute_ref_image_size` Match/Max: dims identical to xuan `compute_h3_ref_image_size` (0 diff).
- `sample_ref_video`: sampled_frames / latent_t / qwen_timestamps_sec identical to xuan ref video sampling (0 diff).
- `validate_prompt_tags`: accept/reject set identical to xuan `validate_h3_multimodal_prompt_tags`.
- `build_packed_layout`: position_ids / segments byte-identical to xuan `build_h3_multimodal_packed_layout` for same inputs.

## Acceptance

- All host unit tests pass.
- API signatures stable across C++ and Python mirrors.
- No crashes on empty / missing refs, zero-length audio, single-frame video.
- Ref latents + packed layout handed to item 40 conditioning + item 25 layout without modifying
  existing `xpu/` paths.
