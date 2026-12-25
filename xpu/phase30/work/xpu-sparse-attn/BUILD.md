# Build — xpu-sparse-attn (Intel Arc B70 / oneAPI DPC++ 2026.2 + XMX)

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- Intel oneAPI 2026.2 (icpx/dpcpp, level_zero or OpenCL GPU backend)
- CMake ≥ 3.24 (optional; direct icpx also works)

## 1. Build

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2

# Host reference build (any C++20 host, no GPU needed — compiles standalone)
cmake -S xpu-sparse-attn -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target xpu_sparse_attn_host
cmake --build build -j$(nproc) --target xpu_sparse_attn_test

# SYCL device build (B70 only; requires the DPC++ icpx/icx compiler —
# with any other compiler CMake warns and configures host targets only)
cmake -S xpu-sparse-attn -B build_sycl -DCMAKE_BUILD_TYPE=Release -DXPU_BUILD_SYCL=ON
cmake --build build_sycl -j$(nproc)
```

Direct icpx (no CMake):
```bash
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -O3 -std=c++20 \
  -I xpu-sparse-attn/include \
  xpu-sparse-attn/src/attn_sparse_xpu.cpp \
  -o libxpu_sparse_attn
```

No oneDNN required for the prototype (compute is done with SYCL sub-groups +
joint_matrix/ESIMD XMX path). If you want oneDNN matmul for the exact blocks,
link `-ldnnl` (future fast path; see DESIGN.md §9).

## 2. Compile status (honest)

This environment has no DPC++ compiler / Arc B70, so the source has NOT been
compiled here. The XMX joint_matrix implementations (`xmx_qk_bf16` /
`xmx_pv_bf16` + fused-kernel integration) are **real device code now, not
stubs** — see `NOTES-IMPL.md` for the structure, the exact oneAPI 2026.2 API
assumptions (all joint_matrix calls are behind one-line shims), the SLM
budget (exactly 64 KiB/workgroup), and the B70 bring-up + acceptance runbook.
Host-side pure logic (bf16 RNE, ordered-fp16, top-k selection, online-softmax
merge order) is unit-tested in `tests/test_sparse_attn.cpp` and compiles as
plain C++20.

## 3. Integration into xuan-XPU port

Per attention layer (K/V change per layer in DiT):

```cpp
xpu_sparse_attn::SparseAttnConfig cfg;  // topk_ratio 0.10-0.20, block 64
size_t wsb = xpu_sparse_attn::sparse_workspace_bytes(S_q, S_kv, H, cfg);
// allocate workspace once (device, reused across layers/steps), via pinned staging
auto ev1 = xpu_sparse_attn::launch_sparse_prep_xpu(q, k, v, workspace, wsb, ...);
auto ev2 = xpu_sparse_attn::launch_attn_sparse_xpu(q, k, v, out, S_q, S_kv, H, scale, cfg, workspace, wsb, depends_on={ev1});
q.wait();
```

Fallback: if `S_kv` is too large (NK > 65535) or `topk_ratio <= 0`, call your
existing dense path unchanged. Do not modify the dense/p10 code.

## 4. Linking with xpu-xmx-kernels

The sparse module is self-contained (defines its own `f32_to_bf16_rne` /
`bf16_to_f32` helpers, now inline in the header so the host tests exercise
the same code as the device). On B70, the `xmx_qk_bf16` / `xmx_pv_bf16`
implementations can be swapped for calls into `xpu-xmx-kernels` joint_matrix
primitives if desired; no cross-module dependency is required.
