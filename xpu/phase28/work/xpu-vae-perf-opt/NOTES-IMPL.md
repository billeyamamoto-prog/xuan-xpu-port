# NOTES-IMPL — oneDNN / XMX fast-path implementation notes (xpu-vae-perf-opt)

Date: 2026-12-23. This replaces the previous returning-false stubs (and the
stopped mid-work partial attempt, whose bugs are listed below). Everything here
was written **without a compiler or GPU**: this machine has no g++, no icpx/DPC++,
no oneDNN headers, and no B70. Host-side logic is standard C++20 and reviewed
statically; **all device-side behavior needs B70 + DPC++ verification**.

## 1. Per-op status

| Op | Status | Engine | Notes |
|----|--------|--------|-------|
| conv3d_bf16 | **implemented** (needs B70) | oneDNN `convolution_direct` | bf16 + f16; stride 1, pad 0, dilation 1; explicit `ncdhw`/`oidhw` layouts; bias via bias memory; scratchpad_mode::user |
| conv1d_bf16 | **implemented** (needs B70) | oneDNN `convolution_direct` | bf16 + f16; `ncw`/`oiw` |
| conv_transpose1d_bf16 | **implemented** (needs B70) | oneDNN `matmul` (per batch × kernel tap) | bf16 only (see §3.3); stride 2, pad 0 fixed; zero-init + bias-on-first-tap + `sum` post-op for overlapping taps |
| linear_bf16 | **implemented** (needs B70) | oneDNN `matmul` | bf16 + f16 (+ isfinite output check in f16); explicit stride descriptors; bias memory `{1,N}` |
| attention_bf16 | **implemented** (needs B70) | oneDNN `matmul` ×2 + SYCL online-softmax epilogue | flash-style tiling; f32 scores/accumulator; bf16 P; causal mask; **oneDNN chosen over joint_matrix — see §2**; BF16 only |
| swiglu_ffn_bf16 | **implemented** (needs B70) | oneDNN `matmul` ×3 + SYCL silu-mul epilogue | row-chunked (≤512 rows / workspace-bounded); epilogue launch ≤ 98,304 WI via `for_each_1d`; BF16 only; weights torch `nn.Linear` layout `w1,w2 [ffn_inner,dim]`, `w3 [dim,ffn_inner]` |
| rvq_quantize_bf16 | **implemented** (kernel, needs B70) | own SYCL kernel (`for_each_1d` chunked) | bf16 distance, f32 accumulation, int32 codes + bf16 dequant; no extra workspace; BF16 only |
| attn_projection_bf16 | **implemented** (needs B70) | routes through the linear matmul path | per batch: `y_b [C,Ta] = W [C,D] × x_b [D,Ta]`; BF16 only |
| f32↔bf16 conversions | implemented (needs B70) | own SYCL kernels | chunked ≤ 98,304 WI |
| FP32 mode | baseline passthrough | — | all fast paths return `false` → caller's scalar kernels (unchanged) |

## 2. oneDNN vs joint_matrix for attention — decision

Chosen: **oneDNN batched matmul (QK^T and PV) + a separate fused
online-softmax/rescale SYCL kernel** — the lower-risk structure. Reasons:

1. oneDNN matmul primitives on Intel GPU give f32 accumulation from bf16 inputs
   with a single well-tested code path; `joint_matrix` requires exact sub-group
   tiling, `lsc` load/store layout care and hand-verified numerics that cannot be
   checked here (no compiler, no GPU). Risk of silent wrong-results is much
   higher for a hand-rolled joint_matrix flash kernel.
2. The epilogue work that must be custom (scale, causal mask, online softmax
   max/sum update, accumulator rescale, RNE bf16 cast) is a small bounded
   elementwise kernel — easy to keep ≤ 98,304 work-items and to parity-check
   against `ref_attention_bf16`.
3. oneDNN `matmul` natively supports batched (3-D) memory descriptors with
   explicit stride descriptors, which is exactly the "explicit ldq/ldk/ldv/ldo"
   requirement (here: batch stride `D`, row stride `H*D`, element stride 1 for
   Q/K/V; tile-local dense strides for S/P/acc).

Documented trade-off: the matmul path launches ~`3 × ceil(Sq/BQ) × ceil(Sk/BK)`
primitives+kernels per layer (tile sizes adapt to the workspace: BQ ≤ 512, BK ≤
2048), which is far fewer than Phase 15's ~33k per-block sidecars but **not**
the "≤ 1 launch per op type per step" design goal. A single fused joint_matrix
flash kernel remains the follow-up if launch overhead dominates after B70
profiling; the API does not change (same `attention_bf16`).

## 3. Design notes per op

### 3.1 attention (flash-style tiling)
Workspace layout (256-aligned): `S [H,BQ,BK] f32 | P [H,BQ,BK] bf16 |
acc [H,BQ,D] f32 | m [H,BQ] f32 | l [H,BQ] f32 | oneDNN scratchpad (rest)`.
Per query block (q0, BQa = min(BQ, Sq−q0)) and key tile (k0, BKa = min(BK, Sk−k0)):
1. `S = Q_blk × K_tile^T` — batched over H: A `{H,BQa,D}` strides `{D,H·D,1}`,
   B `{H,D,BKa}` strides `{D,1,H·D}`, C f32 (tile-local strides).
2. `softmax_update_rows` kernel (one WI per (h,q)): running max `m`, sum `l`,
   accumulator rescale by `exp(m_old − m_new)`, `P = exp(scale·S − m)` bf16 RNE,
   causal mask (`sk > q_global` → 0, with an early break in the max scan).
   Sentinel `kNegInf = −1e30` avoids `exp(−inf − (−inf)) = NaN` on all-masked
   tiles (rescale forced to 0 when nothing accumulated yet).
3. `acc += P × V_tile` — batched matmul, f32 out, `sum` post-op.
4. After the key loop: `attention_normalize` kernel → `out = bf16(acc / l)`.

`attention_workspace_bytes(Sq,Sk,H,D)` returns the conservative **default-tile**
requirement (BQ=64, BK=512) + 4 MiB scratchpad allowance and is independent of
Sq/Sk (tiled); the implementation *grows* tiles to fit a larger budget at
runtime and fails strictly if even the minimum tile (BQ=16, BK=64) does not fit.

### 3.2 SwiGLU
Per row chunk r (≤ 512 and ≤ 7/8 of workspace): `gate = x@w1^T+b1` (f32 out),
`up = x@w2^T+b2` (f32 out), fused `h = silu(gate)·up` (bf16), `out = h@w3^T+b3`
(bf16). Residual add is the caller's job (`out` is write-only; the header
documents this). `eps` is kept for API compatibility and unused.

### 3.3 conv_transpose1d
Implemented as per-(batch, tap) matmuls instead of `dnnl::deconvolution_forward`
because the API stores weights `[C, Cout, Kw]` (torch `ConvTranspose1d` layout,
input-channels-major) while oneDNN deconvolution expects `[Cout, C, Kw]`;
repacking per call would need an extra device copy. Output plane is zero-init
(`q.memset`), the k=0 execution carries the bias, k>0 executions use a `sum`
post-op (taps overlap: output position `i·2+2` receives tap k=2 of row i and
tap k=0 of row i+1). BF16 only for now; f16 needs B70 validation.

### 3.4 Precision
- FP32: every fast path returns `false` (baseline passthrough).
- BF16: oneDNN bf16 in / f32 accumulate / bf16 out (oneDNN does the RNE cast);
  custom kernels cast with `f32_to_bf16_rne` (bit-identical to xuan's
  `bf16_round_f32`).
- F16: conv3d/conv1d/linear run the same primitives with `data_type::f16`
  (buffers are *interpreted* as IEEE half — caller must supply f16 data), then a
  `f16_output_check` kernel verifies all outputs are finite (bitwise exp≠31)
  and fails → fallback otherwise. attention/swiglu/rvq/conv_transpose1d return
  `false` in F16 mode (needs B70 validation first).

## 4. Safety rules — how they are enforced

- **Device pointers only**: every fast path validates all pointers with
  `sycl::get_pointer_type(ptr, q.get_context())` and rejects host/unknown
  pointers *before* any launch (a host pointer into a kernel crashes the driver
  with an xe Oops).
- **Pinned staging**: unchanged — the caller stages host→device; this module
  never copies from host pointers (it refuses them).
- **≤ 98,304 work-items per launch**: every custom kernel goes through
  `for_each_1d` (chunks into ≤ 98,304-WI launches); oneDNN primitives are
  library-managed (not custom launches). `config.max_batch_items` is validated
  at `configure()`; the launch cap itself is the constant 98,304.
- **Strict workspace bounds**: scratchpad comes only from the caller's
  workspace (`scratchpad_mode::user`); the real primitive scratchpad size is
  checked at runtime (`scratch_ok`); tiles are chosen to fit the provided
  workspace; nothing is allocated inside the module (the stopped partial
  attempt's `malloc_device` in swiglu is gone).
- **No VRAM overcommit**: no hidden allocations; workspace helpers give
  conservative requirements; oversubscription is impossible via this module.
- **One engine/handle per process**: `dnnl::sycl_interop::make_engine(q)` is
  created once (mutex-guarded function-local static), bound to the first
  device; later calls on a different device fail → scalar fallback.
- **In-order queue required** for chained fast paths (attention, swiglu,
  conv_transpose1d, f16 checks): `q.is_in_order()` is verified; otherwise fail.
- **Scalar fallback**: any failure (unavailable oneDNN, bad shape, small
  workspace, non-finite f16 output, wrong device, engine error) → `return
  false` with a descriptive `err`; callers keep their bit-exact scalar kernels.

## 5. Fixed bugs from the stopped partial attempt

1. Header never defined `__host_bfloat16`/`__hip_bfloat16` (uncompilable even
   with SYCL headers) → host shim added (guarded, shared with xpu-sparse-attn).
2. `ref_conv3d_bf16` weight index omitted the `Kt·Kh·Kw` factor for `ic`
   (wrong results for C > 1) → fixed; multi-IC test added.
3. `ref_attention_bf16` used non-existent `std::expf` and had a dead
   `scores[1024]` stack array → rewritten (std::exp, vector accumulator,
   causal option added).
4. `swiglu_ffn_bf16` referenced an undefined `bias` variable, typo'd error
   string, allocated a device buffer with `malloc_device` (unbounded, outside
   workspace accounting) and freed it immediately after submit (use-after-free
   race) → whole path rewritten on matmul + workspace.
5. `conv_transpose1d_bf16` kernel had a redeclared `ic` (compile error) and
   single-channel math → replaced by the matmul-tap path.
6. `attention_bf16` device body was a per-(q,h) scalar loop mislabeled as XMX,
   with a `float acc[128]` stack array and `std::sqrtf` → replaced by the
   oneDNN + epilogue path.
7. `attn_projection_bf16` was inverted (returned a stub failure *when* XMX was
   enabled and ran a scalar loop otherwise) → routes through the linear GEMM.
8. rvq/attn_projection hard-failed when the total work-items exceeded 98,304
   although `for_each_1d` exists precisely to chunk → chunking used.
9. Conv/linear "fast paths" were scalar per-output SYCL loops (no XMX/oneDNN)
   → replaced by oneDNN primitives; misleading `XPU_USE_XMX_KERNELS` bodies
   removed.

## 6. What is verified vs not

Verified (statically, here):
- Host path compiles-as-reviewed: standard C++20 only; header/source signature
  consistency checked by script (all methods, workspace helpers, refs); brace /
  paren / preprocessor balance checked; host tests extended (config gates,
  workspace bounds incl. tile-bounded attention, RNE ties, multi-IC conv3d/1d,
  hand-computed attention incl. causal + Sk=1, RVQ incl. Ta=2 layout,
  host-build fallbacks for every fast path).
- Formulas: attention tiling index math, convT1d tap overlap arithmetic
  (`out_L = 2(L−1)+Kw`), RVQ layouts, bf16 RNE bit behavior.

NOT verified (needs B70 + DPC++, oneAPI 2026.2 / oneDNN 2026.1):
- Compilation of the SYCL/oneDNN sections (`-fsycl` device pass, lambda
  device-copyability, `sycl::exp/fmax` inside kernels).
- oneDNN 2026.1 API spellings used (verify-points below).
- Runtime behavior: engine/queue interop, primitive cache hits, scratchpad
  sizes, actual performance vs the §BENCHMARK targets.

### oneDNN verify-points (check against installed headers on B70)
1. `dnnl::sycl_interop::make_engine(const ::sycl::queue&)` and
   `make_stream(const dnnl::engine&, const ::sycl::queue&)` — if the queue
   overload is missing, use `make_engine(q.get_device(), q.get_context(),
   engine::kind::gpu)`.
2. `dnnl::matmul::primitive_desc(eng, a_md, b_md, bias_md, c_md, attr)` arg
   order (bias before dst).
3. Bias descriptor `{1, N}` tag-free (dims+strides ctor) accepted by matmul;
   conv bias `{Cout}`.
4. `post_ops::append_sum(1.0f)` + `attr.set_post_ops` on matmul with f32 dst.
5. `memory::desc(dims, dt, strides)` explicit-stride ctor for batched 3-D
   matmul descs (batch stride, row stride, 1).
6. Format tags `ncdhw`, `oidhw`, `ncw`, `oiw` for user layouts.
7. `#include "dnnl.hpp"` + `"dnnl_sycl.hpp"`; CMake `find_package(DNNL)` →
   `DNNL::dnnl` target.
8. `sycl::get_pointer_type(ptr, ctx)` (in `<sycl/usm.hpp>`, pulled in by
   `<sycl/sycl.hpp>`); `queue::is_in_order()`.
9. oneDNN GPU bf16 convolution supports the 5-D `ncdhw` user layout directly;
   if a shape is unsupported the primitive creation throws → the code returns
   false → scalar fallback (safe, but watch for fallback storms in logs).

## 7. B70 build commands

```bash
# one-time
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2 (DPC++ + oneDNN 2026.1)

# 1) Host-only sanity (no GPU needed)
cd xpu-vae-perf-opt
g++ -std=c++20 -Wall -Wextra -O2 -I include \
    src/vae_perf_opt.cpp tests/test_vae_perf_opt.cpp -o test_vae_perf_opt
./test_vae_perf_opt

# 2) CMake SYCL build with all fast paths
cmake -S . -B build_sycl -DCMAKE_BUILD_TYPE=Release \
      -DXPU_BUILD_SYCL=ON -DXPU_USE_ONEDNN=ON -DXPU_USE_XMX_KERNELS=ON
cmake --build build_sycl -j$(nproc)

# 2b) Direct icpx (no CMake)
icpx -fsycl -fsycl-unnamed-lambda -O3 -std=c++20 -I include \
     -DXPU_USE_ONEDNN -DXPU_USE_XMX_KERNELS \
     src/vae_perf_opt.cpp -c -o vae_perf_opt.o
```

## 8. B70 verification runbook (device — all marked "needs B70")

Preconditions: Arc Pro B70 (32 GB), oneAPI 2026.2, oneDNN 2026.1, in-order SYCL
queue on `gpu:0`, USM device allocations, caller-side pinned staging.

1. **Compile gate**: build per §7; fix any verify-point from §6 first.
2. **Per-op parity (scalar vs fast path)** — for each op, run the existing
   scalar kernel and the fast path on identical bf16 inputs; compare with
   `rel_l2_bf16` and max-abs-diff:
   - conv3d `[1,24,31,128,224] × [24,24,3,3,3]` — relL2 ≤ 3e-3, max abs ≤ 2e-3
   - conv1d `[1,32,400] × [32,32,3]` and convT1d stride-2 — same budgets
   - linear `[num_patches,24]→[num_patches,dim]` — relL2 ≤ 3e-3
   - attention `Sq=Sk=37740,H=32,D=128` (non-causal **and** causal vs
     `ref_attention_bf16` on small shapes; scalar-kernel comparison on big
     shapes) — relL2 ≤ 3e-3; RVQ: exact int32 code equality
   - swiglu `[seq,dim,ffn_inner]` — relL2 ≤ 3e-3
   - Workspace: assert every call's `workspace_bytes ≥ *_workspace_bytes(...)`
     and that a deliberately-too-small workspace returns `false` (not crash).
3. **Safety checks** (SYCL profiler / level-zero trace):
   - no launch > 98,304 work-items (all custom kernels via `for_each_1d`);
   - no host pointer ever passed to a kernel (USM validation active);
   - VRAM peak < budget (no overcommit; only caller allocations + workspace).
4. **F16 sweep**: conv3d/conv1d/linear with `precision=F16`; verify isfinite
   check triggers on a poisoned buffer and the op fails cleanly.
5. **End-to-end** (video VAE decode through the integrated caller):
   - 39f: wall ≤ **60 s** (Phase 15: 366 s), relL2 vs torch-bf16 gold ≤ 3e-3
   - 124f: wall ≤ **8 min** (Phase 15: 2988 s), relL2 ≤ 3e-3
   - audio encode: RVQ + AttNProjection ≥ 10× vs scalar FP32
6. **Fallback drill**: with oneDNN removed (host build of the caller), confirm
   all `use_xmx_*`-gated calls return false and the scalar path reproduces
   Phase 15 outputs bit-exactly.

## 9. Risks

- oneDNN API spelling drift (§6 verify-points) — compile-time, cheap to fix on
  B70.
- oneDNN bf16 conv/deconv shape support on GPU: unsupported combos throw →
  fallback (correct but slow); watch logs.
- Attention launch count (~3·⌈Sq/BQ⌉·⌈Sk/BK⌉ per layer) may not reach the ≤60 s
  39f target alone; tile tuning (BQ/BK), or the joint_matrix single-kernel
  follow-up, may be required.
- `softmax_update_rows` is O(BKa) per WI with an inner O(D) rescale loop —
  fine for D ≤ 512; very large BKa with small BQa can underutilize.
- f16 range: outputs are isfinite-checked; inputs are not (poisoned f16 inputs
  produce poisoned outputs → caught at the output check; conv/linear only).
- The benign same-value flag race in `f16_output_check` (all writers store 1u)
  is intentional; switch to `sycl::atomic_ref` if the B70 toolchain warns.

---

## phase 24 (item 93): F16 fast path is FAIL-CLOSED

The F16 fast path is **disabled by default** (`kF16FastPathEnabled = false`
in `src/vae_perf_opt.cpp`, header `vae_perf_opt.hpp`).  Every `VaePrecision::F16`
call to a public fast-path method returns `false` (err contains "F16 fast path
is disabled (fail-closed, phase 24)") **before** any oneDNN engine / primitive
/ SYCL kernel is created, so callers fall back to their scalar SYCL kernels.
`VaePerfOptConfig::is_fast_path_enabled()` also returns false for F16.

Reason: the Phase 23 GPU smoke saw the oneDNN 2026.1 f16 conv3d path on B70
produce relL2 2.5e3 with finite=NO (the old `f16_output_check` only tested
isfinite and wrongly returned true), and a second run tripped a
`libze_intel_gpu.so` host GPF + 2 xe engine resets.  F16 is re-enabled only
after an isolated Phase 25 investigation (single minimal shape, fresh process,
dmesg watch, fpmath_mode / blocked layout / BF16-storage + caller conversion,
and a re-check of `f16_output_check`).

`f16_output_check` is now hardened: it rejects non-finite (NaN/Inf) f16 bits,
|v| > 65504 (overflow) and, when an f32 reference is supplied, relL2 > 5e-2
(double precision, host-side); the device flag uses `atomic_ref::fetch_max`
(no lost-update race).  Pure predicates `f16_decode`, `f16_output_bits_ok`,
`f16_output_relL2_ok` live in the header and are covered by host tests
(NaN / Inf / -Inf / overflow / large-relL2 / phase-23 signature).

BF16 (default) and FP32 paths are unchanged: the phase-24 GPU regression
re-ran the 9 BF16 ops (conv3d, conv1d, convt1d, linear, attention,
attention_causal, swiglu, rvq, attnp) — all PASS as in Phase 23, reset_count
23 -> 23.
