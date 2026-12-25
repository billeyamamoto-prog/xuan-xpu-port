# Build — xpu-elementwise (host C++20, no GPU, no DPC++, no B70)

## 1. Build host C++ reference + test (compiles anywhere)

```bash
cmake -S xpu-elementwise -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_elementwise_host xpu_elementwise_test
./build/xpu_elementwise_test
```

Or direct:

```bash
g++ -O2 -std=c++20 -I xpu-elementwise/include \
    xpu-elementwise/src/elementwise_xpu.cpp \
    xpu-elementwise/tests/test_elementwise.cpp \
    -o xpu_elementwise_test
./xpu_elementwise_test
```

## 2. Compile status (honest)

Pure host C++20. No DPC++ compiler, no Arc B70, no GPU needed. Nothing is
"compiled on B70" — this module runs entirely on the host CPU and produces
elementwise/GEMM results that feed item 26 (attention), item 31 (fusion), and
item 40 (conditioning). SYCL device kernels are structured for fill-in on B70
(oneAPI DPC++ 2026.2) but are not present in this prototype.

## 3. Integration into xuan-XPU pipeline (items 26 + 31 + 40)

Per DiT block / conditioning layer:

```cpp
xpu_elementwise::ElementwiseXpu elem(cfg);
// RMSNorm (norm1/norm2/final)
elem.rmsnorm_bf16(x, norm_w, y, rows, dims, eps, q, &err);
// QK RMSNorm + RoPE (in-place on packed qkv)
elem.qk_rmsnorm_rope(qkv, S, H, D, rot_dim, cos, sin, qk_eps, q, &err);
// SwiGLU (MLP)
elem.swiglu_bf16(gate, up, out, rows, ffn, q, &err);
// Residual / gated residual
elem.residual_add_bf16(x, delta, out, n, q, &err);
elem.gated_residual_bf16(x, gate, value, out, n, q, &err);
// bf16 GEMM (condition_proj / patch embed / any linear)
elem.gemm_bf16_f32acc_bias_bf16out(A, W, bias, C, M, N, K,
                                   /*k_split=*/false, 0, q, &err);  // bit-exact sequential
```

All kernels read device pointers only; weights staged once via pinned buffer;
chunked via `rows_per_launch` to ≤ 98,304 work-items. Do not modify existing
xpu/ paths; this module is independent (fallback only).
