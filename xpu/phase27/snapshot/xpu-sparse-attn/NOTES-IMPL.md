# NOTES-IMPL — XMX joint_matrix implementation (this revision)

> **PERF (Phase 26, this revision): see §10 at the end** — bottleneck arithmetic
> from the B70 measurements, the cooperative-selection + K/V-staging rewrite,
> instrumentation counters, the B70 measurement plan, and the 250 ms verdict.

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

## 10. PERF — Phase 26 (bottleneck analysis + optimization pass)

Status: static analysis + implementation only (no compiler/GPU here). The team
measures on B70. Everything device-side below is **[B70]**.

### 10.1 Arithmetic model (S=37,740, H=32, D=128, block 64, topk_ratio 0.10)

| quantity | value |
|---|---|
| NQ = NK = ceil(37740/64) | 590 |
| slots = H x NQ | 18,880 |
| exact blocks/slot | ~59 (topk) (+sink/diag inside the cap) |
| MACs/block | QK 64x64x128 + PV 64x64x128 = 1.049 M |
| MACs/slot | ~61.9 M |
| MACs/layer (XMX math) | 1.169 T (= 2.34 TFLOPs) |
| K/V DRAM+L2 traffic/layer | ~35.6 GiB (59 blocks x 32 KiB x 18,880) |
| **XMX peak model** | 120 TOPS -> 19.5 ms/layer (needs all 32 Xe-cores saturated) |
| **Per-EU-share model** | 1 WG (256 th) fills 1 EU; each EU gets ~1/16 of a core's XMX (~234 GFLOP/s) -> per slot 124 MFLOP / 234 GFLOP/s = 530 us solo; layer = 18,880/128 concurrent x 530 us ~ **78 ms** — i.e. with 256-thread WGs the *machine* is thread-full but each WG serializes its joint_matrix ops through one EU's XMX share. Floor range: **20-160 ms/layer** depending on how wide a sub-group's mul_add is on the XMX pipes. |
| Selected-blocks memory floor | 35.6 GiB / ~600-900 GB/s ~ 40-60 ms (L2/L3 reuse across slots reduces DRAM, not L2) |

Implied utilization at the measured 1.226 s/layer: 2.34 TFLOP / 1.226 s =
**1.9 TFLOP/s = 1.6% of 120 TOPS** — 8-60x above any floor.

### 10.2 Decomposition from the team's own two measurements (the key result)

fused(topk 0.10) = 1226 ms; fused(topk 0.20) = 1472 - 69.8 (patched prep) =
1402 ms. topk 0.10 -> 59 exact blocks/slot; 0.20 -> 118.

- Marginal cost of +59 blocks/slot: (1402-1226) ms / (59 x 18,880 blocks) =
  **158 ns/block throughput** -> 2.1 MFLOP / 158 ns = **13.3 TFLOP/s at the
  margin = 11% of peak, ~44% of the per-EU XMX share. The per-block XMX math
  is HEALTHY** (joint_matrix is almost certainly hardware-active — emulation
  would be ~10x slower than this).
- Fixed per-slot cost: 1226 - 176 = **1050 ms/layer = 7.1 us solo/slot**
  (1050e-3 x 128 concurrent / 18,880). At the 250 ms target the whole slot
  budget is 1.7 us — so **the fixed overhead is 4x the entire target**, and it
  is NOT attention math.

What costs ~7 us fixed per slot in the old code, ranked:

1. **Sequential per-thread proxy scan in the top-k selection** (dominant):
   `select_topk_blocks` walked kb = 0..589 SEQUENTIALLY per thread — 590
   dependent GLOBAL loads feeding an insertion decision, ~15-24k cycles of
   load latency (~7-11 us). Redundant x256 threads (identical work).
2. **Private-memory spill traffic**: `sel_idx[64]/sel_val[64]/s_row[64]` are
   dynamically indexed per-thread arrays -> per-thread scratch (global-backed
   spill). Insertion shifts (~59 x ~30 x 2R+2W) + P staging (~128
   accesses/block x 59) land in L1 but burn the LSU.
3. **Pooled-tail double scan** (~531 unselected blocks, 2 passes, strided —
   cheap, ~1-2 us).
4. Q stage + O init + epilogue (~1 us).

### 10.3 Changes made (this revision) and expected gain

| change | why | expected |
|---|---|---|
| **Cooperative top-k selection** (`coop_select_blocks`): strided 256-bin histogram of the ordered-u16 proxy keys (2-level: high byte threshold, low byte for ties, exact-tie rank fallback), forced sink/diag enumerated by thread 0, candidate list assembled in SLM | kills the 590-load sequential scan (now 3 strided passes ~2.3 reads/thread) and the private-array spill; the SET is exact and host-mirrored in the tests | 7.1 -> ~1.5-2.5 us/slot fixed -> base 1050 -> **~250-400 ms**... more precisely with 1+2+3 addressed: base ~**0.20-0.30 s** |
| **K/V SLM staging + double buffer** (128 KiB layout, gated on device local_mem_size >= 131072): K_i/V_i staged coalesced once per block, K_{i+1}/V_{i+1} prefetched into the other buffer during block i | removes the 4x scattered global tile re-reads inside joint_matrix (32 B rows at 8 KiB stride) — those become SLM reads; prefetch hides part of the staging latency | marginal 158 -> ~80-120 ns/block -> blocks/layer 176 -> **~90-130 ms** at topk 0.10 |
| **P overlays the dead K half** of the active buffer (staged variant): softmax reads scores (S) and writes P (KV buffer) in one pass | disjoint buffers -> no in-place shrink, no `s_row` registers, one fewer barrier/block | part of the fixed-cost cut above |
| **Prep restructure**: kernel A computes each k_blk_mean exactly once (was ~594x); kernel B computes q_blk_mean + proxy dots from the means; q_mean normalized on EVERY consuming thread (fixes the lane-0-only bug the team found); both launches WG-loop-capped at 384 WGs (98,304 work-items) | matches the team's prep patch; prep 69.8 -> **~2-5 ms** (memory-bound: ~620 MB reads) |
| **Instrumentation**: 256-byte `SparseAttnStats` block at the workspace tail (magic, xmx_blocks, scalar_blocks, slots_done, tail_blocks, kv_staged, prep_mode) + `sparse_read_stats()` host reader | first B70 run attributes time and confirms the XMX/scalar split | — |
| output stays bf16 | already bf16 RNE; relL2 2.27e-3 << 5e-3 at default ratio | no change needed |

Projected total at topk 0.10: prep 2-5 ms + fused base 200-300 ms + blocks
90-130 ms = **~0.29-0.44 s/layer**; with the marginal-block improvement
holding, **250 ms is at the optimistic edge** — see the verdict in 10.6.

### 10.4 What the first B70 run must confirm ([B70])

1. `SparseAttnStats` after one layer (read with `sparse_read_stats` after
   `q.wait()`):
   - `xmx_blocks` ~ 1.11M, `scalar_blocks` ~ 18,880 (edge blocks) -> XMX path
     confirmed active. If `xmx_blocks` ~ 0 -> joint_matrix emulated/gate
     failed -> stop, fix shapes first (16x16 bf16 x SIMD32, or
     reqd_sub_group_size(16) experiment).
   - `kv_staged == 1` (B70 local_mem_size = 131072 >= 131072) -> staged path
     ran. If 0, the SLM allocation is being refused -> measure with the
     unstaged path and report.
   - `slots_done == 18,880`, `tail_blocks ~ 18,880 x 531`.
2. Wall time at topk 0.10 and 0.20 (3 repeats): recompute the marginal
   (dt/59 blocks) and the fixed (dt - marginal x 59) exactly as in 10.2.
   - Fixed dropped to <= 2 us/solo-slot (~0.30 s/layer): cooperative selection
     worked -> proceed.
   - Fixed still > 4 us/solo-slot: the remaining suspects are the tail double
     scan and SLM barrier cost -> instrument by running with
     `diagonal=false, sink_kv1=0` (shrinks forced enumeration) and
     `topk_min=4, topk_cap=8` (shrinks selection + blocks) to bisect.
3. Marginal at ~80-120 ns/block -> staging worked. Still ~160 ns -> L2 isn't
   absorbing the staged loads; try `topk_cap=32` (halves K/V footprint) and
   re-measure.

### 10.5 Measurement plan (exact commands shape)

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-sparse-attn -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/xpu_sparse_attn_test                 # host logic incl. new mirror tests
# device: link the module into the team harness as before (launch signatures
# unchanged; workspace now needs +256 B — sparse_workspace_bytes covers it).
# Per layer: read stats after q.wait():
#   xpu_sparse_attn::SparseAttnStats st;
#   xpu_sparse_attn::sparse_read_stats(q, workspace, wsb, &st);
```

Go/no-go ladder: (a) counters confirm XMX + staging -> (b) fixed <= 2 us ->
(c) marginal <= 120 ns -> ship; (b) fails -> bisect with the knobs above;
(a) fails -> the structure cannot use XMX as-is (escalate to ESIMD or a
sub-group-size-16 variant).

### 10.6 Verdict: is <= 250 ms/layer reachable?

With this structure: **plausible but not guaranteed**. Floor models say
20-160 ms; the measured marginal says the XMX math itself is worth ~176 ms at
topk 0.10 (13.3 TFLOP/s at the margin), and this pass attacks it (staging) and
the 1050 ms fixed overhead (cooperative selection). Projection lands
~0.29-0.44 s. To go below 250 ms reliably, the next lever (in order):

1. **Multi-slot batching per WG**: process 2 (h,qb) slots per WG iteration
   (2x Q resident, shared K/V streams) — halves the per-slot fixed cost
   again and doubles XMX queue depth per EU.
2. **Two candidate blocks per QK/PV pass** (interleaved A/B tiles): doubles
   arithmetic intensity per SLM read.
3. **32-row q-blocks** (halves S per stage and O to 16 KiB -> allows 4
   KV buffers + bigger tiles), or **128-col D-tiles** if the XMX shapes
   allow 16x32x16.
4. **Persistent-kernel restructure** (one launch for the whole model step,
   slots consumed from a global queue) — removes the 2-launch + tail
   barriers; CPU-side changes outside this module (fusing prep into the
   fused kernel's first slot iteration) would remove the prep launch
   entirely.

If after this pass the measured fixed cost is gone and the marginal stays
~158 ns/block, the layer floor is ~176 ms + ~50 ms memory = ~230 ms — i.e.
250 ms is then decided by XMX pipe width, not by software, and option 1
becomes the only meaningful lever.
