# Phase 18 patches — B70 SYCL (icpx -fsycl) compile/link fixes (10 remaining FAILED targets)

Each `p18_<module>.patch` is a unified diff **against the Phase-17 snapshot**
(`xpu/phase17/snapshot/`), with `a/` / `b/` prefixes, i.e. apply from a copy of
that snapshot root:

```bash
cd /tmp/xuan-xpu-p18
for p in .../xpu/phase18/patches/p18_*.patch; do patch -p1 < "$p"; done
```

All 7 patches apply cleanly (`git apply --check` OK), and the result is
byte-identical to `xpu/phase18/snapshot/` (verified with `diff -rq`).

Phase-17 snapshot = Phase-16 snapshot + phase17 patches. Phase-18 snapshot is
exactly the result of applying these 7 patches to the Phase-17 snapshot.

| patch | what it fixes |
|---|---|
| `p18_xpu-av-vd.patch` | `launch_rmsnorm_qk_rope` / `launch_rmsnorm_head`: added an **FP32 `norm_w` overload** (the decoder stages norm weights as `const float*`; xuan's ViT3D RMSNorm weight is FP32) and kept the bf16 overload. `launch_ffn_swiglu`: added the **2-matrix ViT3D FFN overload** (stacked gate+up `ff_w1` [2F,D] + `ff_w2` [D,F] + residual, no separate out_w/bias — see xuan `run_vit3d_block_gpu`) and kept the old 3-matrix overload; driver call switched to the 2-matrix form. **CMakeLists genex** `$<$<CXX_COMPILER_ID:Intel>:-fsycl>` → `$<$<CXX_COMPILER_ID:Intel,IntelLLVM>:-fsycl>` so icpx (compiler id `IntelLLVM`) actually compiles with `-fsycl` (this module had been silently compiled against the host stub). |
| `p18_xpu-qwen3vl-encoder.patch` | `RuntimeBuffers.hidden_f32` is **`float*`** (the .cpp passes it to kernels taking `float*`, and `plan_device_bytes` budgets 4 bytes/elem); added the missing `launch_convrot_quant_i8_bf16` kernel (rotate+quantize bf16 attention output to int8 activation for the non-XMX o_proj fallback) and wired the o_proj fallback to it (it was passing bf16 as the int8 GEMM `a_i8` argument). |
| `p18_xpu-bf16-attn.patch` | `bf16_flash_kernel`: **kernel signature takes `local_accessor` by value** (removed the `handler& cgh` kernel parameter, which SYCL does not allow); the command-group handler in `launch_attn_bf16_flash_xpu` constructs both `local_accessor`s and they are passed to the kernel. `bf16_flash_reference_f32` writes `float*` (the static_cast to `__hip_bfloat16*` was a type error) — the reference is f32. |
| `p18_xpu-sparse-attn.patch` | `attn_sparse_fused_kernel`: signature takes the 3 `local_accessor`s by value (no `handler&` kernel parameter); the launcher constructs them from the cgh. Added the missing `v_scale` kernel parameter (it was referenced in the epilogue but never declared). `bit_cast<uint16_t>(float)` (size mismatch) replaced by reading the stored candidate index as float value. `q.fill(v_scale, 1.0f, H*D)` (the host-stub memcpy spelling; oneAPI's `fill` is a templated member on the pointer) replaced by a 1-D `parallel_for` overwrite kernel. 3-D `q.parallel_for(nd_range<3>, …)` → `q.submit(cgh.parallel_for(nd_range<3>, …))` (oneAPI's `queue::parallel_for` does not accept a 3-D nd_range; `handler::parallel_for` does). |
| `p18_xpu-longctx.patch` | Defined `kThreadsPerWG = 256` / `kMaxWorkgroups = 384` (missing constants; 384×256 = 98,304 work-items/launch cap). `qchunked_flash_attn_kernel`: takes the 2 `local_accessor`s by value (no `handler&`); launcher constructs them. `xpu_longctx_xpu.cpp`: functions live directly in `namespace xpu_longctx` (not a nested `kernels::`), fixed the qualified calls; `return fail(err, …), {};` (bool → sycl::event) → `fail(err, …); return {};`. **CMakeLists genex** `Intel` → `Intel,IntelLLVM` so the module really compiles with `-fsycl`. |
| `p18_xpu-video-vae-encode.patch` | `EncoderSchema.level_max_blk` added (driver reads/writes it) and the duplicate `Impl::level_max_blk` removed. `Impl::is_staged()` and `Impl::encode_tile_moments_device(...)` declared on Impl (were defined/called out-of-line without a declaration). `Conv3dSpec` → `xpu_vae::sycl_kernels::Conv3dSpec`. `stage()`: `sycl::event` is not contextually convertible to bool → explicit `have_upload` flag; `static_cast<const char*>(data.data())` → `reinterpret_cast`; `q.memcpy(..., std::vector<sycl::event>)` → single event dependency (oneAPI signature); single-frame path calls `encode_fcn3d_direct_f32` through the wrapper (not on `impl_`). Added a 3-argument `for_each_1d(q, total, body)` overload (driver used it; module helper took 4 args). **CMakeLists genex** → `Intel,IntelLLVM`. `onednn_conv3d.cpp` rewritten against the **oneDNN 2026.1 C++ API** (`convolution_forward::primitive_desc`, `sycl_interop::make_engine(device, context)` / `make_stream(engine, queue)`; the old `convolution_forward::desc` class and `padding_kind` no longer exist). |
| `p18_xpu-conditioning-elementwise-sycl-kernels.patch` | Test-only fixes in `tests/test_conditioning_elementwise_kernels.cpp`: the f32 reference buffers (`out_ref`, `C_ref`, `y_ref`-style) are `std::vector<float>`; comparisons convert the bf16 kernel outputs to f32 (the old code `reinterpret_cast<const float*>(bf16_vector.data())` read 2-byte elements as 4-byte floats); references use the **bf16-rounded** inputs the kernel actually sees (the pre-rounding f32 draws gave relL2 ~3e-3 from quantization noise); the RNE expectations for 0.5/1.5/2.5/3.5 were wrong (these values are exactly representable in bf16) — replaced with exact-value checks and real ties-to-even cases (1+2^-8 → 1.0, 1+2^-7+2^-8 → 1+2^-6). Result: **19/19 PASS** (was 6/11–19/0 after the type fix; see REPORT). |

Notes
- The patches are **relative to `xpu/phase17/snapshot/`** (= phase16 snapshot +
  phase17 patches), not the original bot-2 tarballs.
- `xpu/phase18/snapshot/` is exactly the result of applying these 7 patches to
  `xpu/phase17/snapshot/`.
- All edits were made on B70 `/tmp/xuan-xpu-p18` first; bot-2 was not touched.
- No git commit.
