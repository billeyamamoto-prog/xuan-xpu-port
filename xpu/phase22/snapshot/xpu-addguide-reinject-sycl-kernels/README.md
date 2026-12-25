# xpu-addguide-reinject-sycl-kernels — AddGuide / Denoise Mask / Reinject SYCL Kernels

SYCL device kernel implementations for Intel Arc Pro B70 (Xe-LP+, XMX BF16/INT8
dot pipes) + oneAPI DPC++ 2026.2 / oneDNN 2026.1 / SYCL:

- **AddGuide keyframe/audio guide latent selection/placement/update**:
  resolved frame_idx (incl. negative ordinals count-from-end), multi-frame
  guide, timeline offset (FRAME_RESCALE × resolved_frame_index), cond segment
  packing into H3 multimodal packed layout
- **Denoise mask / reinject per-step**: mask==0 locks clean latent (anchor),
  mask==1 keeps model output; per-element replace with grid mask / row mask,
  latent shape/offset, index calculation; sizes S=37,740 (544p) and
  S=149,184 (1088p). Aligns with ComfyUI samplers.py + MiniMaxH3
  `scale_latent_inpaint` semantics.
- **Reinject state**: video/audio denoise mask [0,1], clean latent, token grid
  mask, row mask; per-step O(S) replace pipelined with the DiT compute stream.

## Build status

**NOT compiled here** — this environment has no DPC++ compiler / Arc B70.
Host C++20 reference implementations compile standalone with `g++ -std=c++20`.
SYCL device kernels are stubs structured for fill-in on B70.

See BUILD.md for host + SYCL build instructions.

## Safety rules

- Kernels see device pointers only
- Weights copied once via pinned staging
- Single kernel launch ≤ 98,304 work-items
- No weight overcommit
- Independent module (`xpu-addguide-reinject-sycl-kernels/` only); existing
  `xpu/` paths untouched; scalar item 25/33 fallback retained

## Verification

Run host unit tests (no B70 needed):

```bash
g++ -O2 -std=c++20 -I include \
    src/kernels/reinject_kernels.cpp \
    src/kernels/xpu_common.cpp \
    tests/test_reinject_kernels.cpp \
    -o test_reinject_kernels
./test_reinject_kernels
```

On B70, build SYCL device kernels with `icpx -fsycl` (BUILD.md §2) and run
device tests bit-exact vs ComfyUI samplers.py + scale_latent_inpaint.
