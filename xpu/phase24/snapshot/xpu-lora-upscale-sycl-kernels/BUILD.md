# Build — xpu-lora-upscale-sycl-kernels (Intel Arc Pro B70 / oneAPI DPC++ 2026.2 / oneDNN 2026.1)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- C++20 compiler (g++/clang++/icpx) for host reference + test (no GPU needed).
- Intel oneAPI 2026.2 (icpx/dpcpp) + oneDNN 2026.1 for SYCL device kernels
  (B70 only).

## 1. Build host reference + test (C++20, compiles anywhere)

```bash
cmake -S xpu-lora-upscale-sycl-kernels -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_lora_upscale_sycl_kernels_host \
         xpu_lora_upscale_sycl_kernels_test
./build/xpu_lora_upscale_sycl_kernels_test
```

Or direct:

```bash
g++ -O2 -std=c++20 -I xpu-lora-upscale-sycl-kernels/include \
    xpu-lora-upscale-sycl-kernels/src/kernels/lora_fold_kernels.cpp \
    xpu-lora-upscale-sycl-kernels/src/kernels/xpu_common.cpp \
    xpu-lora-upscale-sycl-kernels/src/kernels/upscaler_3d_kernels.cpp \
    xpu-lora-upscale-sycl-kernels/tests/test_lora_upscale_kernels.cpp \
    -o xpu_lora_upscale_sycl_kernels_test
./xpu_lora_upscale_sycl_kernels_test
```

## 2. Build SYCL device kernels (B70, oneAPI DPC++ 2026.2 / oneDNN 2026.1)

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-lora-upscale-sycl-kernels -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_BUILD_SYCL=ON
ninja -C build -j$(nproc) xpu_lora_upscale_sycl_kernels_sycl
```

On B70, replace the host reference stubs in `src/kernels/*` with real SYCL
device kernels:
- `lora_fold_kernels.cpp` → XMX `joint_matrix` INT8 ConvRot GEMM + Hadamard
- `upscaler_3d_kernels.cpp` → L3-tiled im2col+GEMM 3D conv + slab loop
- `xpu_common.cpp` → shared bf16 RNE / Hadamard / quant helpers

oneDNN 2026.1 matmul/convolution primitives support BF16 with FP32
accumulation, matching item 40/44 rounding strategy.

## 3. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the SYCL device portions
are NOT compiled. Host C++20 reference implementations compile standalone; run
`./xpu_lora_upscale_sycl_kernels_test` to validate bf16 RNE, Hadamard ConvRot,
LoRA fold, Stage C slab plan on the host before porting kernels to B70.

## 4. Integration with item 37 (xpu-lora-upscale)

These SYCL kernels replace the stub bodies in item 37's
`src/lora_fold_xpu.cpp` and `src/upscaler_3d_xpu.cpp`. The host wrapper classes
(`LoRAFolderKernels`, `Upscaler3DKernels`) delegate to these kernels.

Integration flow (per denoise step / pass):
```
1. LoRA fold (once per LoRA switch, before B1):
   LoRAFolderKernels::fold_multi_lora_inplace(q, targets, loras, &err)
2. Stage C (once per two-pass, B1 -> C -> B2):
   for each slab: Upscaler3DKernels::upscale_slab(q, ...)
```
Do not modify existing `xpu/` paths; item 37's host driver remains the entry
point, delegating to these kernels.
