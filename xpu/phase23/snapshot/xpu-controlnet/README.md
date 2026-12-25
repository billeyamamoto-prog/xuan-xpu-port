# xpu-controlnet — xuan-XPU ControlNet / Control Hint Support

Standalone ControlNet / control hint support for the xuan-XPU pipeline on
Intel Arc Pro B70 (oneAPI DPC++ 2026.2 / oneDNN 2026.1 / SYCL).

## What this provides

- Control types: Depth / Canny / Pose / Tile / Inpaint (H3ControlNetMode)
- Control hint: image or video, control scale, timestep range (start/end
  percent), pass2 flag, inpaint mask
- Control schedule: percent_to_h3_sigma + compute_controlnet_active_steps
- Integration: control hint latents packed as cond segments (kind=CondVideo,
  img_update=0) into H3MultimodalPackedLayout; injected into DiT conditioning
  via packed-segment row masking
- Reuses item 17/27 VAE encoder, item 42 preprocess, item 25/33 pipeline

## Build status

**NOT compiled here** — this environment has no DPC++ compiler / Arc B70.
Host C++20 reference implementations compile standalone with `g++ -std=c++20`.
No SYCL device kernels are required for control hint injection (control hints
are conditioning tokens).

See BUILD.md for host build instructions.

## Safety rules

- Independent module (`xpu-controlnet/` only); no edits to existing `xpu/`
  paths
- No private files/keys/personal data; all media paths caller-supplied
- Device pointers only in kernels (none required for control hint injection)
- Weights copied once via pinned staging; single kernel launch ≤ 98,304
  work-items; no weight overcommit

## Verification

Run host unit tests (no B70 needed):

```bash
g++ -O2 -std=c++20 -I include \
    src/controlnet_kernels.cpp \
    tests/test_controlnet.cpp \
    -o xpu_controlnet_test
./xpu_controlnet_test
```

On B70, cross-validate control hint latent vs ComfyUI ControlNet gold
(relL2 ≤ 3e-3) and controlled generation vs ComfyUI ControlNet output
(relL2 ≤ 3e-3).
