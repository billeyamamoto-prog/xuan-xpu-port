# Build — xpu-sparse-attn (Intel Arc B70 / oneAPI DPC++ 2026.2)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- Intel oneAPI 2026.2 (icpx/dpcpp, level_zero or OpenCL GPU backend)
- CMake ≥ 3.24 (optional; direct icpx also works)

## 1. Build

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
icpx -fsycl -O3 -std=c++20 \
  -I xpu-sparse-attn/include \
  xpu-sparse-attn/src/attn_sparse_xpu.cpp \
  -o libxpu_sparse_attn  # or link into your xuan-XPU port
```

No oneDNN required for the prototype (compute is done with SYCL sub-groups +
joint_matrix/ESIMD XMX path). If you want oneDNN matmul for the exact blocks,
link `-ldnnl` and set `XPU_SPARSE_USE_ONEDNN=1` (future fast path; see DESIGN.md §8).

## 2. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the source has NOT been
compiled. Treat `attn_sparse_xpu.cpp` as a prototype sketch: the joint_matrix /
SLM layout and `reqd_sub_group_size` must be validated against the installed
oneAPI 2026.2 headers on the B70. The pure host-side math (`sparse_workspace_bytes`,
top-k sizing) is standard C++20 and compiles anywhere.

## 3. Integration into xuan-XPU port

Per attention layer (K/V change per layer in DiT):

```cpp
xpu_sparse_attn::SparseAttnConfig cfg;  // topk_ratio 0.10-0.20, block 64
size_t wsb = xpu_sparse_attn::sparse_workspace_bytes(S_q, S_kv, H, cfg);
// allocate workspace once (device, reused across layers/steps)
auto ev1 = xpu_sparse_attn::launch_sparse_prep_xpu(q, k, v, workspace, wsb, ...);
auto ev2 = xpu_sparse_attn::launch_attn_sparse_xpu(q, k, v, out, S_q, S_kv, H, scale, cfg, workspace, wsb, depends_on={ev1});
```

Fallback: if `S_kv` is too large (NK > 65535) or `topk_ratio <= 0`, call your
existing dense path unchanged. Do not modify the dense/p10 code.
