# NOTES-IMPL — XMX joint_matrix implementation (this revision)

Status: **implemented, NOT compiled.** This machine has no DPC++, no oneAPI,
and no Arc B70. Everything below that touches device code is marked
**[B70]** and must be verified with oneAPI DPC++ 2026.2 on the B70 before it
is trusted. The host path (plain C++20) is unchanged in behavior and keeps
compiling without SYCL device support.

---

## 1. Structure choice (task option (b), with a caveat)

**Chosen:** the fused kernel drives joint_matrix ops through the two helpers
(`xmx_qk_bf16` / `xmx_pv_bf16` + internal `_impl` variants) — i.e. "the fused
kernel inlines joint_matrix ops directly", reached through helper calls.

**Rejected:** option (a), "the two helpers enqueue small joint_matrix kernels
per call". The helpers are called from inside the single fused kernel; a
device-side function cannot enqueue kernels with this signature, and splitting
QK/PV into separate launches per block would multiply launch counts by
H×NQ×topk — exactly the launch-overhead failure mode the redesign exists to
remove (DESIGN.md §1). Re-enqueueing from host per block would also change the
fused-kernel design, which the task forbids.

**Consequence:** the helpers are *whole-workgroup cooperative device
functions*. Every work-item of the calling workgroup executes the same calls
(they contain grouped `it.barrier()` and sub-group joint_matrix ops). The
public signatures are unchanged; the internal `xmx_*_impl` variants add the
row strides needed to load K/V tiles straight from global memory.

## 2. What was implemented (per helper) [B70]

### `xmx_qk_bf16` (QK^T, scores are overwritten, not accumulated)

```
scores[r*lds + c] = attn_scale * Σ_d Q[r,d]·K[c,d],  r∈[0,tq), c∈[0,tk), d∈[0,D)
```

* 16×16 bf16 joint_matrix tiles; output [tq,tk] covered by 16 tiles
  (4×4), distributed over the 8 sub-groups (2 tiles each, `blk += num_sgs`).
* D=128 split into 16-deep chunks: `A` tile = Q rows × d-chunk, row_major,
  from SLM; `B` tile = K^T chunk, loaded **col_major with ld = k_row_stride**
  so element (d,c) = K[c][d] — K stays in global memory, no transposed copy.
* f32 `accumulator` tiles, `mul_add` accumulate across chunks.
* `attn_scale` applied after the tile stores by an elementwise pass over the
  valid [tq,tk) region (joint_matrix fragments are opaque — no per-element
  scaling before store).
* `lds ≥ 64` is required so partial edge tiles never spill into the next row
  of the padded [64,64] score buffer.
* One grouped barrier before return (score completion); the caller's own
  barriers order the softmax phases.

### `xmx_pv_bf16` (PV, accumulates into the persistent O buffer)

```
out_tile[r*ldo + d] += Σ_c P[r,c]·V[c,d],  c∈[0,tk)
```

* P is consumed **as bf16** (task spec: "P[64,64] (softmax probs, bf16)").
  The fused kernel's softmax phase writes P̃ = exp(s − m) bf16 (RNE) into the
  first half of the score buffer, so the PV `A` tiles load bf16 directly.
  The *public* helper (frozen f32-scores signature) first quantizes the f32
  scores to bf16 in place: phase 1 reads each thread's ≤16 elements into
  registers, a grouped barrier separates read/write, phase 2 writes bf16
  (RNE) over the buffer head — no cross-thread in-place hazard. **Destructive**
  to the f32 scores (documented in the header contract).
* Output tiles: [tq,D] covered by 32 tiles (4 row-tiles × 8 d-chunks), 4 per
  sub-group; the f32 accumulator is *loaded from* `out_tile`, `mul_add`-ed
  across the four 16-deep k-chunks, and *stored back* — this is how the
  online-softmax state (previous blocks + rescaling) persists.
* `B` tile = V rows × d-chunk, **row_major with ld = v_row_stride** — V is
  read straight from global memory (V is [tk,D] row-major; no transpose, the
  previous revision's col_major V load computed P·Vᵀ and was wrong).
* `ldo == D` for the fused kernel's SLM accumulator.

### Numerical rules honored

* f32 accumulation everywhere (joint_matrix `accumulator` is f32; the online
  softmax and O buffer are f32).
* bf16 RNE on every store to memory: outputs (`f32_to_bf16_rne`) and P.
* Zero NaN: invalid Q rows / K rows are zero-padded (dot = 0, ignored by the
  softmax which scans only c < klen; pad P columns are explicitly zeroed);
  ragged edge blocks (klen % 16 ≠ 0) take the scalar path so no joint_matrix
  edge tile ever reads past the K/V tensors; l_i == 0 → inv_l = 0 → output 0
  (never 0/0).

## 3. SLM layout and the K/V-from-global decision

Per workgroup (D=128):

| region | shape | bytes |
|---|---|---|
| Q block (bf16, staged once per q-block) | [64,128] | 16 KiB |
| S: f32 scores → bf16 P in first half | [64,64] | 16 KiB |
| O: f32 online-softmax output accumulator | [64,128] | 32 KiB |
| **total** | | **64 KiB exactly** |

K/V tiles are **not** SLM-staged in this revision: adding either (16 KiB
each) exceeds the Xe-HPG 64 KiB workgroup SLM limit once the 32 KiB O buffer
and the 16 KiB score buffer exist. joint_matrix loads them from global device
memory with the row stride instead. Consequences:

* Q *is* staged (read once per q-block, reused by every candidate block —
  unstaged Q would be re-read ~topk× per q-block, ~70 GB/layer at S=37,740).
* K/V tile loads are amplified ~4× (each 16×16 tile is re-read by the
  sub-groups sharing its rows/cols). This traffic is temporally local and
  should be absorbed by L1/L2; K/V blocks are also shared across concurrent
  q-blocks through L3. **[B70]** Measure; if effective bandwidth drops, see
  §9 (fallback plans).

The 64 KiB-exact SLM request is the single biggest hardware risk of this
revision — see §8.

## 4. Fused-kernel inner-loop rewrite (why it was necessary)

The previous attempt's partial device code could not work as integrated:

* `xmx_qk_bf16` stored joint_matrix results into a **per-thread private**
  `local_scores[64]` array — joint_matrix stores are sub-group cooperative
  and require a shared buffer; per-thread private targets are garbage.
* `xmx_pv_bf16` likewise targeted per-thread `acc[128]`, and loaded V
  col_major (computing P·Vᵀ).
* The online softmax read each thread's private row from arrays written with
  lane/column double-strides that the readers did not match; the top-k
  candidate assembly interleaved 32 different per-lane lists by global index;
  the tail merge only reduced within sub-group 0 while per-thread `tail_acc`
  slices were indexed as if globally visible.

The rewritten flow keeps the design (single fused kernel, slot loop,
online softmax over exact blocks, pooled tail, Spark-Reweight, bf16 out,
384×256 cap) but makes the data flow coherent:

1. **Stage Q → SLM** (zero-padded rows), barrier.
2. **Top-k selection** — `select_topk_blocks` (now in the header, host
   tested). Deterministic and run redundantly per thread (identical inputs,
   identical tie-breaks ⇒ workgroup-uniform list with no SLM cost). Thread 0
   publishes the list/count to the workspace `exact_idx` / `exact_cnt`
   slices, which the frozen workspace layout already reserved and the old
   kernel never touched.
3. **Pooled tail first** — the tail reduction (block-mean logits over
   unselected blocks, + Spark-Reweight global-mean-query bias) runs
   cooperatively using the O region as scratch, then *initializes* the
   online-softmax state: O row = tail contribution, m_i = tail_m,
   l_i = tail_l. **This is mathematically identical to merging the tail at
   the end** (online-softmax updates commute; the host test
   `test_block_attn_reference` checks both orders agree to ≤1e-6 relL2 and
   match an f64 reference). It removes the need to keep 516 B of tail state
   alive across the block loop in an already-full SLM.
   *Note:* the previous revision read `global_mean_q` as bf16 pairs although
   the workspace layout and header doc define it as [H,D] **f32** — fixed.
4. **Per candidate block** (XMX iff device-eligible AND `klen % 16 == 0`;
   ragged edge blocks take the scalar path — uniform branch, same buffers):
   * QK^T → S (stride 64), scaled;
   * softmax: thread t < tlen owns row t — reads its score row into
     registers, updates m_i/l_i, rescales its O row by
     `alpha = exp(m_i_old − m_new)`, barrier, then writes P̃ bf16 (pad lanes
     zeroed), barrier;
   * PV: accumulate into O (XMX tiles or scalar row/quarter split);
   * barrier.
5. **Epilogue**: row owners normalize (÷l_i), apply `v_scale`, store bf16 RNE.

The scalar fallback (`scalar_qk_tile` / `scalar_pv_tile`) was rewritten for
the same shared-buffer contract: thread → (row = tid % 64, quarter = tid / 64),
all 256 threads participate, barriers unconditional — and it reads/writes the
exact same S buffers, O rows and P-bf16 lane format as the XMX path, so
scalar-vs-XMX parity is structural, not coincidental.

## 5. bf16 element type

The public API types buffers `__hip_bfloat16`. Two fixes in this revision:

* The stub struct is now defined on DPC++ **device passes too** (the old
  `!defined(__SYCL_DEVICE_ONLY__)` guard removed a type every kernel
  parameter uses — SYCL does not provide `__hip_bfloat16`; the previous file
  could not have compiled its device pass).
* Device joint_matrix tiles use `sycl::ext::oneapi::bfloat16` via pointer
  reinterpretation (`reinterpret_cast<const sycl_bf16*>(ptr)`). Both types
  are standard-layout 16-bit wrappers of the same bf1 pattern; the buffers
  are never aliased as both types simultaneously in a way that requires
  lifetime to overlap. **[B70]** Verify no UBSan/tb-drc complaints.

## 6. API assumptions — verify against oneAPI 2026.2 headers [B70]

Every extension call goes through one-line shims (`jm_fill`, `jm_load_a/b`,
`jm_load_acc`, `jm_store_acc`, `jm_mul_add`, `as_sycl_bf16`) so a spelling
mismatch is a one-line fix. Assumed API (namespace
`sycl::ext::oneapi::experimental::matrix`, header
`<sycl/ext/oneapi/matrix/matrix-intel.hpp>`):

| assumption | notes |
|---|---|
| `joint_matrix<sub_group, T, use, M, N>` constructed from the sub_group | `AccTile acc(sg);` |
| `use::a / use::b / use::accumulator`; `layout::row_major / col_major` | enum `layout` at namespace scope |
| `load(g, m, src, layout, ld)` / `store(g, m, dst, layout, ld)` / `fill(g, acc, 0.0f)` | free functions in the namespace |
| `mul_add(g, acc, a, b)` ⇒ `acc += a·b` (result FIRST) | if 2026.2 names it `joint_multiply`/`mad` or orders args `(g, a, b, acc)`, fix `jm_mul_add` only |
| bf16 16×16×16 tiles legal with SIMD32 sub-groups on Xe-HPG | if not, request sub-group size 16 — that would require re-deriving the 256-thread lane math (`tid/32`, reductions) |
| generic/local address-space pointers accepted by `load`/`store` | SLM tiles are passed as element pointers of `local_accessor` |

Since this machine had no network access, these were written from the public
oneAPI joint_matrix extension as of oneAPI 2025.x and must be diffed against
the installed 2026.2 headers (`$ONEAPI_ROOT/compiler/latest/include/sycl/ext/oneapi/matrix/`).

## 7. Build + verify on the B70 (runbook)

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2

# Host reference (no GPU needed; also builds the unit tests)
cmake -S xpu-sparse-attn -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target xpu_sparse_attn_test
./build/xpu_sparse_attn_test                       # must print all PASS

# SYCL device build (DPC++ only; plain compilers are skipped by CMake)
cmake -S xpu-sparse-attn -B build_sycl -DCMAKE_BUILD_TYPE=Release -DXPU_BUILD_SYCL=ON
cmake --build build_sycl -j$(nproc)

# Direct compiler invocation equivalent:
icpx -fsycl -O3 -std=c++20 \
  -I xpu-sparse-attn/include \
  xpu-sparse-attn/src/attn_sparse_xpu.cpp \
  -o libxpu_sparse_attn.o -c
# Optional AOT for DG2 (faster first launch):
#   -fsycl-targets=spir64_gen -Xsycl-target-backend "-device dg2"
```

First device run — API bring-up (before any perf claims):

```bash
# 1) diff the joint_matrix shims against the installed headers:
grep -n "mul_add\|joint_multiply\|void load\|void store\|void fill" \
  $ONEAPI_ROOT/compiler/latest/include/sycl/ext/oneapi/matrix/*.hpp
# 2) compile the SYCL target; fix shim spelling if needed (§6).
# 3) run one layer with SYCL_PI_TRACE=1 / UR_LOG_LEVEL=debug to confirm
#    the 64 KiB SLM request is accepted (no CL_INVALID_WORK_GROUP_SIZE /
#    kernel argument errors).
```

Acceptance run (S=37,740, D=128, H=32, topk_ratio from
`topk_ratio_for_relL2(5e-3)`):

1. **Correctness vs dense**: relL2(sparse, XMX path) ≤ **5e-3** per layer vs
   the existing dense sidecar output.
2. **Scalar-vs-XMX parity**: same inputs, `use_xmx` forced off (skip the
   `sparse_xmx_available` true-branch or run on a device where it returns
   false) vs on: relL2 between the two outputs ≤ 1e-3 (both quantize P to
   bf16 and accumulate f32; differences come only from mul-order and the
   16×16 tiling).
3. **Performance**: sparse wall time ≤ dense 0.50 s/layer; goal ≤ 250 ms/layer
   at S=37,740. Record S=149,163 for reference (no threshold).
4. **Safety**: single launch ≤ 98,304 work-items (384 × 256 — verified in the
   host test); VRAM peak < 32 GiB; kernels see device pointers only (no host
   pointer ever enters a kernel — grep for raw `new`/`malloc` results in
   kernel args: there are none; everything flows through the caller's device
   allocations).
5. **Workspace**: `sparse_workspace_bytes` unchanged; `exact_idx`/`exact_cnt`
   are now actually used (written by thread 0 of each slot).

## 8. Risks (ranked)

1. **[B70] SLM = exactly 64 KiB.** If the driver refuses the allocation or
   occupancy collapses, the fallback plan is: split O into two d-halves and
   run the candidate block loop twice per half (QK recomputed per pass,
   ~2× QK flops and K traffic; SLM drops to 48 KiB). Code change is confined
   to the fused kernel's block loop.
2. **[B70] joint_matrix API spelling/shapes** (§6) — contained in shims.
3. **[B70] bf16 16×16×16 with SIMD32 sub-groups** — if unsupported, the
   kernel needs `reqd_sub_group_size(16)` and a re-derived lane mapping
   (the scalar helpers and reductions hardcode 32-lane groups).
4. **[B70] K/V global-read amplification (×4)** — should be L1/L2-absorbed;
   if not, revisit K staging by shrinking O (see §8.1 plan) or interleaving
   sub-group tile assignment so each K/V row-range is read by one SG only.
5. **Uniform-m vs per-row-m**: not applicable — this revision keeps per-row
   m_i (row-owner threads), so the underflow cliff of block-global maxima
   does not exist. alpha underflow (exp(−huge) → 0) is benign: it rescales
   prior mass to 0 exactly when the new max dominates it.
6. **Per-thread redundant top-k** costs ~NK reads/thread (L1-broadcast) and
   spills ~640 B/thread of private scratch (sel_idx/sel_val/s_row). At
   NK=590 this is noise; at NK=65535 (allowed before the dense fallback) it
   is linear-in-NK work per thread — acceptable for the prototype, revisit
   if large-NK shapes matter.
7. **`std::string* err` parameters on device**: never dereferenced in device
   code (the fused kernel passes `nullptr`; `fail()` guards on null). Do not
   pass a real `std::string` from device code.

## 9. Verified vs needs-B70 summary

* **Verified here (host, pure logic):** bf16 RNE bit vectors + round trip;
  ordered-fp16 monotonicity; top-k selection (forced sink/diag, score fill,
  tie-breaks, caps); tail-first vs tail-last merge equivalence and f64
  reference tracking (≤5e-3, the acceptance bar); workspace sizing; work-item
  cap math; brace/signature consistency (static review; no compiler here).
* **Needs B70 + DPC++ 2026.2 (everything device-side):** compilation of the
  device pass; joint_matrix shim spellings; 16×16 bf16 shapes with SIMD32;
  64 KiB SLM acceptance; numerical parity (XMX vs scalar vs dense);
  performance vs the 250 ms goal; VRAM and work-item ceilings in practice.

---

## phase 24 (item 93): first gated GPU runs on B70 + prep launch fix

Phase 24 ran the fused kernel on the B70 (Arc Pro B70 Graphics) under a strict
gate: single process, single in-order queue, synthetic data, tiny shapes,
pre/post xpu-smi / dmesg / zombie checks, STOP on any xe Engine reset.

1. **Bug fixed in the host launch of `sparse_prep_kernel`**: the old
   `nd_range<3>` with `lws (256,1,1)` and `gws.x = ceil(NK/8)` threw
   "Local work-group size {1,1,256} is greater than global range size
   {1,1,1}" whenever `NK <= 7` (S_kv <= 448) — e.g. the S=128 test shape.
   The launch is now a 1-D work-group grid of `ceil(NK/8)*ceil(NQ/8)*H`
   groups x 256 threads, and the kernel decodes (kb_tile, qb_tile, h) from the
   linear group id.  No change to the math.
2. **Test hook**: `-DXPU_SPARSE_FORCE_SCALAR` forces `sparse_xmx_available()`
   to false at compile time (never defined in production builds) so the same
   64 KiB-SLM fused kernel can be exercised through the in-kernel scalar
   sub-group path before XMX.
3. **GPU results** (all PASS; Engine reset count 23 -> 23 across every run,
   no Oops, no zombie, GPU idle after):
   - S=128, H=1, D=128, topk_ratio=1.0 (NQ=NK=2, gws=512, lws=256):
     scalar relL2 2.2403e-3 (maxabs 4.88e-4, finite) 5.9 ms;
     XMX relL2 2.2403e-3 (maxabs 4.88e-4, finite) 3.5 ms (first XMX launch
     ~48 ms incl. JIT).
   - S=256, H=2, D=128, topk_ratio=1.0 (NQ=NK=4, gws=2048, lws=256):
     scalar relL2 2.2675e-3 6.3 ms; XMX relL2 2.2675e-3 3.8 ms.
   Dense reference: host dense attention (f32 accumulate, bf16 RNE).
4. **Not yet done (Phase 25)**: large shapes / real weights / gold; the
   formal same-value race in the tail-vec publication (read of smem_o[d] by
   row owners concurrent with row 0 writing the same value — benign value,
   flagged for cleanup); SLM 64 KiB = 2 WGs/XVE occupancy risk (if needed,
   split O into two d-halves -> 48 KiB); XMX-vs-scalar parity check at
   scale (they match here at relL2 0 difference: same output values).

---

## phase 25 (item 95): large-shape perf bench + optimized prep

Phase 25 benchmarked the fused kernel on B70 at S=1,024 / 4,838 / 37,740 (H=32,
D=128, synthetic data, no weights/gold) under the same gated procedure:
single process, single in-order queue, pre/post xpu-smi/dmesg/zombie checks,
STOP on any xe Engine reset.  **No reset, no Oops, no crash** (Engine reset
count 23 -> 23 across every run; GPU idle after; 0 zombie).

1. **Sanity**: phase 24 small shapes re-verified with the phase 25 build:
   S=128/H=1/D=128 and S=256/H=2/D=128 scalar/xmx all PASS (relL2
   2.2403e-3 / 2.2675e-3 identical to phase 24, finite).
2. **Large shapes (phase 24 prep)**: S=1,024 total ~8.2 ms (prep 5.9 + fused
   2.2), S=4,838 total ~67.7 ms (prep 58.8 + fused 8.9), S=37,740 total
   ~4.90 s (prep 3.66 s + fused 1.24 s).  Scalar fused at S=37,740 is 6.13 s
   (XMX fused is ~5x faster).  All finite (no NaN/Inf).
3. **Optimized prep (this patch)**: the phase 24 prep recomputed each K-block
   mean for every (qb_tile,kb) pair (594x redundant at S=37,740: 91.9 G
   element loads for 0.155 G distinct) -> `prep_means_kernel` computes each
   block mean once, `prep_proxy_kernel` computes the proxy rows.  S=37,740
   prep drops 3,662 ms -> 69.8 ms (52x), total 4.90 s -> 1.296 s/layer
   (fused unchanged 1.226 s).  S=4,838 prep 58.8 -> 1.35 ms; S=1,024
   5.9 -> 0.265 ms.  Quality: dense-ref relL2 at S=1,024 (rows=16)
   8.5308e-1 (opt) vs 8.5289e-1 (orig); S=4,838 9.4433e-1 vs 9.4375e-1;
   exact_cnt totals identical (18,880 rows x 59 blocks at 37,740/t0.10).
4. **Latent bug found (phase 24 prep, recorded for the record)**: the old
   `q_mean[d] = reduce_over_group(sg, q_mean[d], plus<float>())` gives the
   token SUM to every lane, but `q_mean[d] /= tlen` ran only on lane 0 -> the
   k loop read unscaled q_mean on lanes 1..31 (124 of 128 dims).  The old
   proxy was therefore ~64x the intended block-mean dot with the 4 lane-0 dims
   scaled; ranking is similar (exact output rms 1.0371e-3 vs 1.0375e-3 at
   S=37,740/t0.10) but not the intended formula.  The phase 25 prep computes
   the intended q_blk_mean . k_blk_mean dot.
5. **topk ratio (opt build)**: S=37,740 topk=0.10 -> topk_eff=59, total
   1,296 ms; topk=0.20 -> topk_eff=64 (capped at topk_cap=64), total
   1,472 ms.  S=4,838 topk=0.10 -> topk_eff=7, 10.2 ms; topk=0.20 ->
   topk_eff=15, 20.2 ms.
6. **Comparison**: dense sidecar attention 0.50 s/layer (task) / 0.327 s/layer
   (phase 12 measurements) at S=37,740; old Spark 8.70 s/layer.  Phase 25
   sparse total = 1.296 s/layer (1.226 s fused + 69.8 ms prep) -> ~2.6x
   denser than dense 0.50 s, ~6.7x faster than old Spark 8.70 s.  The fused
   kernel itself is 1.226 s (2.5x dense) at ~1.9 TOPS effective.
7. **VRAM**: budget-style print before allocation: S=37,740 H=32 (Q,K,V,out
   each 294.8 MiB; workspace 42.1 MiB) total 1.193 GiB = 3.9% of 30.30 GiB;
   xpu-smi Memory Used observed max 415 MiB during the run (no peak high-water
   captured; allocation footprint 1.19 GiB).  Well under the 24 GiB target.
8. **Not done**: real weights/gold parity; dense kernel side-by-side (the
   xpu-longctx dense flash is a correctness-first prototype not validated at
   this scale; we compare against the documented dense numbers); XMX-vs-scalar
   relL2 on large S (both finite; scalar 6.13 s vs XMX 1.23 s fused at 37,740).
