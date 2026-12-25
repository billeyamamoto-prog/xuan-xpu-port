# Build — xpu-cross-attn-grounding (Intel XPU / oneAPI DPC++ 2026.2)

Prerequisites (host build machine; no B70 needed for host build):
- C++20 compiler (g++/clang++) for host code + test (no GPU needed).
- Intel oneAPI 2026.2 (icpx/dpcpp) for SYCL device kernels (B70 only).

## 1. Build host library + test (C++20, compiles anywhere)

```bash
cmake -S xpu-cross-attn-grounding -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_cross_attn_grounding_host xpu_cross_attn_grounding_test
./build/xpu_cross_attn_grounding_test
```

Or direct g++:

```bash
g++ -O2 -std=c++20 -Wall -Wextra \
  -I xpu-cross-attn-grounding/include \
  xpu-cross-attn-grounding/src/sycl_kernels.cpp \
  xpu-cross-attn-grounding/src/cross_attn_grounding_xpu.cpp \
  xpu-cross-attn-grounding/tests/test_cross_attn_grounding.cpp \
  -o xpu_cross_attn_grounding_test
./xpu_cross_attn_grounding_test
```

## 2. Build SYCL device kernels (B70, oneAPI DPC++ 2026.2)

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
cmake -S xpu-cross-attn-grounding -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_BUILD_SYCL=ON
ninja -C build -j$(nproc) xpu_cross_attn_grounding_sycl
```

## 3. XMX fast path (B70, future)

To delegate QK/attention to `xpu-xmx-kernels`, build with
`-DXPU_USE_XMX_KERNELS=ON` and add `xpu-xmx-kernels/include` to the include path:

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-cross-attn-grounding -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_USE_XMX_KERNELS=ON \
  -DXMX_KERNELS_DIR=/path/to/xpu-xmx-kernels
ninja -C build -j$(nproc) xpu_cross_attn_grounding_host
```

## 4. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the SYCL portions have NOT
been compiled. `configure()`, `plan_device_bytes()`, and host reference logic are
standard C++20 and compile standalone; run `./xpu_cross_attn_grounding_test` to
validate on the host before porting kernels to B70.

## 5. Integration into xuan-XPU port

Per DiT block:

```cpp
xpu_cross_attn_grounding::CrossAttnGroundingXpu ca;
xpu_cross_attn_grounding::CrossAttnConfig cfg;
cfg.hidden_size = 5376; cfg.ref_hidden_size = 5376;
cfg.num_heads = 56; cfg.head_dim = 96;
cfg.share_kv_with_self_attn = true;
ca.configure(cfg, &err);
size_t need = ca.plan_device_bytes(S_max, S_ref_max);
// allocate ONE device buffer from VMM pool
ca.stage(q, device_buffer, need, &err);
// per DiT block:
ca.cross_attend(dit_hidden_q, ref_latent_k, ref_latent_v,
                cross_attn_out, S, S_ref, &err);
// residual add: dit_hidden += cross_attn_out (caller)
// optional KV sharing with self-attention:
float* self_k = nullptr; float* self_v = nullptr;
ca.cache_kv_for_self_attn(ref_latent_k, ref_latent_v, S_ref,
                          &self_k, &self_v, &err);
ca.release();
```

No private files, keys, or internal paths are required or included.
