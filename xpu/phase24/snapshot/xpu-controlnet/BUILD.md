# Build — xpu-controlnet (Intel Arc Pro B70 / oneAPI DPC++ 2026.2 / oneDNN 2026.1)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- C++20 compiler (g++/clang++/icpx) for host reference + test (no GPU needed).
- Intel oneAPI 2026.2 (icpx/dpcpp) + oneDNN 2026.1 — reserved for future
  ControlNet model inference SYCL kernels (not required for control hint
  injection, which is host-side conditioning).

## 1. Build host library + test (C++20, compiles anywhere)

```bash
cmake -S xpu-controlnet -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_controlnet_host xpu_controlnet_test
./build/xpu_controlnet_test
```

Or direct:

```bash
g++ -O2 -std=c++20 -I xpu-controlnet/include \
    xpu-controlnet/src/controlnet_kernels.cpp \
    xpu-controlnet/tests/test_controlnet.cpp \
    -o xpu_controlnet_test
./xpu_controlnet_test
```

## 2. Build SYCL device kernels (B70, oneAPI DPC++ 2026.2 / oneDNN 2026.2)

Not required for control hint injection. Reserved for future ControlNet model
inference kernels:

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-controlnet -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_BUILD_SYCL=ON
ninja -C build -j$(nproc) xpu_controlnet_sycl
```

## 3. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so nothing is compiled here.
Host C++20 reference implementations compile standalone; run
`./xpu_controlnet_test` to validate percent_to_h3_sigma, active steps,
request parsing, hint video size, and packed layout injection on the host.

## 4. Integration with items 25/33/40/44

ControlNet is conditioning-side only. Control hint latents are encoded via
item 17/27 VAE encoder, resized via item 42 preprocess, and packed as cond
segments (kind=CondVideo, img_update=0) into the H3MultimodalPackedLayout
(item 25). The DiT backbone consumes them via existing attention/MLP
(item 26/31) — no DiT block changes required.

Integration flow (per denoise step):
```
1. parse_request() — validate ControlHintSpec (host, no GPU)
2. resolve_hint() — hint media -> latent shape (caller encodes via item 17/27)
3. build_active_schedule() — compute_controlnet_active_steps from sigmas_v
4. inject_into_packed_layout() — add cond segment to packed layout
5. strength_at_step() — control strength at each step (0.0 if inactive)
6. DiT forward — cond segment consumed by attention/MLP (item 26/31)
```

Do not modify existing `xpu/` paths; this module is independent (fallback only).
