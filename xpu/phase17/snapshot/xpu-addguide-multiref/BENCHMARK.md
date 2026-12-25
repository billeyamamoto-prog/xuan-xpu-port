# Benchmark plan — AddGuide / denoise mask / multi-reference (XPU)

Run on B70 (Arc Pro B70 32GB, oneAPI 2026.2). Gold: ComfyUI MiniMaxH3AddGuide /
ref-inputs / inpaint (owner venv, read-only).

## Configs
- Modes: T2VA / FL2VA / Ref2VA / H3Image
- AddGuide: single frame / multi-frame (>=5) / audio guide; frame_idx positive
  and negative; ref_image_size "match" vs "max"
- Multi-reference: 1–3 images, 1–2 videos, 1–2 audios
- Denoise mask: anchor ratio 0% / 25% / 50% / 100%; lock_audio on/off

## Metrics
- Packed layout parity: segment kind / img_update / audio_update byte-identical
  to ComfyUI gold for same prompt.
- Reinject correctness: masked rows == clean latent (anchor), unmasked rows ==
  model output; audio lock leaves audio unchanged.
- AddGuide: negative frame_idx resolves to correct resolved_frame_index +
  timeline offset; multi-frame guide crops to 17k+5.
- Per-step reinject overhead (ms) vs DiT step time (target ≪ DiT step).
- VRAM: mask tensors tiny (<1 MB for S=37,740); no extra DiT weight copies.

## Acceptance (from handoff)
- Packed layout matches ComfyUI gold byte-for-byte on all segment kinds.
- Reinject step produces identical latents to ComfyUI inpaint (relL2 ≤ 1e-4).
- No weight overcommit; device pointers only in kernels; ≤98,304 work-items.

## Procedure
1. Build host C++ (g++) and run parity against ComfyUI packed layout for the
   configs above (no B70 needed).
2. On B70, build SYCL reinject kernel; time per-step reinject vs DiT step.
3. End-to-end: generate Ref2VA with AddGuide + inpaint mask; compare video to
   ComfyUI gold (PSNR / relL2).
