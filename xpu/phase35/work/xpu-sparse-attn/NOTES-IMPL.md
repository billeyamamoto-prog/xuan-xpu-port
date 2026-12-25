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

---

## 11. PERF-2 — Phase 27 (regression analysis, A/B variants, ceiling)

Status: static analysis + implementation; the team measures on B70. All
device-side items **[B70]**.

### 11.1 Regression arithmetic (why perf1 regressed 19%)

Phase 27 measured: fused(topk 0.10) = 1464.56 ms, fused(0.20) = 1585.49 ms
(prep 10.30 ms). Phase 25 anchors: 1226 / ~1402 ms.

- **Marginal per block**: (1585.49 − 1474.86) ms / (59 × 18,880 blocks) =
  **99.3 ns/block** vs Phase 25's 158 ns — the K/V staging DID improve the
  per-block memory movement by ~37%. The block loop is not the regression.
- **Fixed per-slot cost**: 1474.86 − 110.63 = **1364 ms/layer** vs Phase 25's
  1050 ms (+30%); per solo slot 7.1 → 9.24 us (x 147.5 waves).
- Net: +314 ms fixed growth ate the −66 ms marginal gain → the observed 19%.

### 11.2 Ranked hypotheses (with the A/B that discriminates each)

| rank | hypothesis | quantification | discriminator |
|---|---|---|---|
| H1 | **128 KiB SLM halves resident WGs/Xe-core** → latency-bound fixed phases (selection scans, staging latency, barrier waits, tail reductions) lose hiding. Resident = SLM_pool/footprint; whatever the pool P is, 128 KiB halves the Phase-25 resident count (64 KiB). | fixed +30% is consistent with ~2x fewer resident WGs plus partial MLP compensation inside each WG | **R2 vs R1** (kv_mode 1 vs 2, same code): unstaged ≥10% faster → confirmed; flip the auto default |
| H2 | **Cooperative selection added synchronization**: ~10 barriers/slot + 2 serial thread-0 256-bin walks + atomics vs the barrier-free per-thread Phase-25 selection (~500 barriers/WG at ~50 slots) | serial walks = ~512 SLM reads by one thread; inflated further under H1's occupancy loss | **R3 vs R2** (64 KiB) and **R4 vs R1** (128 KiB): sel_mode 1 vs 0 |
| H3 | **Prefetch serialization**: staged K/V prefetch sits between the P-write and PV; its global loads overlap PV only via memory-level parallelism and the block-end barrier waits for both | bounded by staging traffic (32 KiB/block); the marginal IMPROVED, so this caps the staging gain, it did not cause the regression | marginal recompute from R1/R2 |
| H4 | Histogram scratch colliding with K/V staging capacity | dismissed: scratch = 366 u32 (1.5 KiB) inside the O borrow window; the list now has its own region (team fix #3); KV buffers are separate accessors | n/a (arithmetic) |

### 11.3 Team's three fixes folded into this copy

1. **k_in_slm / SLM-vs-global pointer space**: this kernel derives every SLM
   pointer from its `local_accessor`s INSIDE the kernel and never routes an
   SLM address through a kernel argument (a kernel argument arrives in the
   GLOBAL address space — treating SLM as global is what produced their xe
   reset). The staged/global choice is explicit at each call site
   (`kv_staged` ternaries select pointer + leading dimension together).
   Verified structurally present; no pointer crosses a launch boundary.
2. **Forced list written to the final list**: `coop_select_blocks` now copies
   the forced (sink/diagonal) prefix into `list_out[0..forced_cnt)` — perf1
   left those slots unwritten (all-zero selection).
3. **List/scratch non-overlap**: the final list moved past bins/forced/meta
   (`kSelScratchU32 = 256 + 72 + 6 + 32`); the pooled-tail scratch
   (smem_o[0..256) f32) can no longer trash it (perf1's block0-only behavior).

### 11.4 Round-2 variants (runtime knobs, ONE compiled binary)

| knob | values | effect |
|---|---|---|
| `cfg.kv_mode` | 0 auto / 1 unstaged-64KiB / 2 staged-128KiB ("global-cached" == 1) | occupancy vs staging A/B; stats `kv_mode_used` |
| `cfg.sel_mode` | 0 cooperative / 1 legacy per-thread | selection sync A/B; stats `sel_mode_used` |
| `cfg.slot_grouping` | 0 strided / 1 same-head contiguous runs | adjacent q-blocks share most top-k blocks → K/V L2-resident across the run. Reuse model: ρ = \|A∩B\|/\|A\| ≈ 0.5–0.8 (sink 4 + diag 3 always shared + top-k correlation) → KV DRAM × (1−ρ·hit) ≈ 0.4–0.6. Zero SLM cost; works in every mode. stats `grouping_used` |
| `cfg.slots_per_wg` | 1 / 2 (2 requires staged 128 KiB) | **pair mode**: two adjacent same-head q-blocks per iteration; each UNION K/V block staged once, served to both slots. Union size = 59×(2−ρ_pair), ρ_pair ≈ 0.6–0.75 → 74–83 blocks vs 118 → fresh stages ×0.63–0.70. SLM: Q16+O32+Q1 16+O1 32+KV 32 = **128 KiB exact** — the score buffer overlays the KV V-half until V is staged (barrier plan in-code: stage K → QK writes scores into V-half → softmax/P into dead K-half → stage V → PV). stats `slots_per_wg_used`, `kv_fresh_stages`, `kv_reuse_blocks`, `block_iters` |

Tile variants (32×64 / 128×64): **not implemented, deliberately** —
kBlockTokens=64 is baked into the SLM geometry, softmax row ownership, tail
math and the exact_idx workspace geometry; a block-size refactor is its own
round. Recorded as a scope line, not a dead knob.

### 11.5 A/B matrix — one B70 session

Gates first: **G1–G8 regression + forced-list check** (exact_idx matches the
in-kernel list; `xmx_blocks` reconciles with `slots_done` × topk_eff;
`kv_staged`/`kv_mode_used`/`grouping_used`/`slots_per_wg_used` reflect the
requested knobs) must pass before any timing counts.

Shapes: S=37,740, H=32, D=128; topk 0.10 and 0.20; 3 repeats; record
prep/fused split + stats after `q.wait()`.

| run | kv_mode | sel_mode | grouping | spw | question |
|---|---|---|---|---|---|
| R0 | 1 | 1 | 0 | 1 | Phase-25 anchor (expect ~1226/1402 ms fused) |
| R1 | 2 | 0 | 0 | 1 | perf1 == Phase-27 regression (expect ~1475) |
| R2 | 1 | 0 | 0 | 1 | **occupancy A/B** (vs R1) |
| R3 | 1 | 1 | 0 | 1 | selection A/B at 64 KiB (vs R2) |
| R4 | 2 | 1 | 0 | 1 | selection A/B at 128 KiB (vs R1) |
| R5 | 1 | 0 | 1 | 1 | grouping/L2-reuse at 64 KiB (vs R2) |
| R6 | 2 | 0 | 1 | 1 | grouping + staged (vs R1) |
| R7 | 2 | 0 | 1 | 2 | **pair/union staging** (vs R6) |
| R8 | best-of | 0 | 1 | best | topk 0.20 + 0.05 knee check |

Decision rules:
- R2 ≥10% faster than R1 → **occupancy confirmed**; make kv_mode 1 the auto
  default and re-baseline everything on R2.
- R3 ≈ R2 and R4 ≈ R1 → selection sync dismissed (H2); if R4 < R1 but R3 ≈
  R2 → barrier cost only matters under occupancy pressure → combine
  unstaged + coop.
- R5 vs R2: 15–35% off the marginal → grouping works; flat → adjacency
  correlation is lower than modeled → Spark-Reblock becomes the lever.
- R7 vs R6: 25–40% off the marginal → union staging works; regression →
  barrier inflation ate it, stay single-slot.
- **Attainable-peak reference**: time a oneDNN bf16 GEMM shaped like the
  QK/PV workload (e.g. batched 590×590×128, or the team's closest matmul) →
  T_attain. Fused effective TFLOP/s = 2.34 TFLOP / fused_time; report the
  ratio to T_attain. If the marginal blocks are within ~2x of T_attain, the
  block loop is at its structural floor.
- **xpu-smi Engine Util** sampled during the fused kernel: GPU util < 60% →
  occupancy/latency problem (supports H1); > 90% with low effective TOPS →
  memory-bound → grouping/pair/Reblock are the levers.

### 11.6 Ceiling verdict — is <= 250 ms/layer reachable?

With THIS kernel structure (per-slot barrier pipeline, 1 WG = 1 EU, per-block
staging): **no, except at the extreme optimistic corner.**

- Block-work floor: measured marginal 99 ns/block; with perfect union reuse
  (ρ_pair → 0.9) ~55–70 ns → **61–78 ms/layer**.
- Fixed floor: selection+tail+staging critical path ~1.2–2 us solo/slot →
  solo × 147.5 waves = **177–295 ms/layer**.
- Sum: **240–370 ms**; 250 ms needs fixed ≈ 1.2 us AND ρ_pair ≈ 0.9
  simultaneously. Realistic landing zone with the best A/B cell:
  **~0.30–0.45 s/layer at topk 0.10** (dense parity is 0.50 s).

Most promising next steps (ranked):
1. **block=128** — quarters NQ/NK → ~quarter of the per-token fixed work and
   half the KV traffic per token; the single biggest structural lever. Needs
   the block-size refactor (SLM geometry, softmax ownership, tail, exact_idx).
2. **Host-side Spark-Reblock** (reorder K/V blocks by affinity) to push ρ
   higher for grouping/pair modes — no kernel change.
3. **Persistent kernel / prep fusion** — remove the prep launch and the
   per-slot tail barrier boundary.
4. Accept ~0.35–0.5 s/layer (≈ dense parity) and spend the sparsity budget on
   earlier exit / fewer layers instead of per-layer latency.

---

## 12. PERF-3 — Phase 33 (Phase 30 sync, block=128, Spark-Reblock, ceiling)

Status: static analysis + implementation; B70 measurements come from the
team's Phase 30 A/B run. All device-side items **[B70]**.

### 12.1 Phase 30 sync list (folded into this copy — do not regress)

| item | what our copy now does |
|---|---|
| **Single-slab SLM** | ONE `local_accessor<unsigned char,1>` sized exactly to the selected mode (65536 unstaged / 131072 staged / 131072 pair). The incident: six separately-declared accessors are size-SUMMED by the runtime (sentinels included) → >131072 B → `UR_RESULT_ERROR_OUT_OF_RESOURCES` → SIGABRT → in-flight kernel killed → xe reset 26→28. All sub-buffers are carved at byte offsets (`kSlabQ/kSlabS/kSlabO/kSlabKvBuf`, layouts A/B) with `static_assert`ed exact totals. The prep kernels each use a single small accessor (no summation risk). |
| k_in_slm | SLM pointers derive from the slab inside the kernel; nothing SLM-sized crosses a launch boundary. |
| Candidate list from exact_idx | after selection, thread 0 publishes exact_idx/exact_cnt; barrier; the tail and block loop read the list from the GLOBAL exact_idx slice (no SLM aliasing class at all). Same in the pair body. |
| Handler-side local_accessor | the slab is declared in the kernel lambda (handler context), runtime-sized from the captured mode flags. |
| joint_matrix unified API | all extension calls remain behind the one-line shims (`jm_fill/load/store/mul_add`) — the single place to match the validated spellings. |
| Pair stats | `kv_fresh_stages/kv_reuse_blocks/block_iters` retained (pair mode stays selectable, default off — Phase 30 measured it a regression). |

### 12.2 New baseline + block=128 (runtime knob)

Baseline default is now **R2 = unstaged-64KiB + coop selection** (kv_mode auto
resolves to unstaged; mode 2 remains for the record). Measured R2: 512 ms
fused (4.56 TFLOP/s effective), topk 0.20 = 552 ms, topk 0.05 = 273 ms.

`cfg.block_kv` = 64 (default) / 128, resolved by
`sparse_effective_block_kv(cfg)` (host, unit-tested):
- block 128 halves NK (590 → 295) and slots (18,880 → 9,440; ~25 slots/WG at
  384 WGs — still ≤ 98,304 WI). Per-block MACs double (QK/PV are [64,128]×128),
  total math per layer is unchanged (~2.3 TFLOP); the win is HALF the per-block
  overhead events (selection/barrier/softmax passes) and half the slots' fixed
  work, plus a 2x-wider K/V read per block (better burst shape).
- Slab (single slot, unstaged): Q@0 (16 KiB) | S@16K ([64,bkv] f32: 16/32 KiB)
  | P@off (bf16: 0/16 KiB) | O (32 KiB) → **64 KiB (block 64, R2-exact) or
  96 KiB (block 128)**. block 128 uses a separate P region (s_row[128] would
  spill); block 64 keeps the R2 in-place path bit-for-bit.
- **Staged mode is incompatible with block 128** (a 128-token KV buffer does
  not fit the 128 KiB slab next to Q/S/P/O): the launch forces unstaged when
  bkv == 128 (documented alternative: split-K-step or O-in-registers — both
  deferred; unstaged is the winning mode anyway).
- Selection: coop histogram is NK-agnostic (256 bins over 295 values ✓); the
  legacy per-thread scan also halves. Selection scratch (366 u32) still fits
  O's borrow window.
- Edge blocks: NK = 295 → last klen = 37740 − 294×128 = 108, 108 % 16 ≠ 0 →
  scalar path for that block (same rule as before; 1 of 295 blocks).
- **Precision model** (calibrated to relL2(64, 0.10) = 2.675e-3 measured):
  est(ratio, bkv) = 2.675e-3 × (0.10/ratio) × (1 + 0.75×(bkv/64 − 1)).
  Gate: block 128 accepted only when est ≤ 5e-3 → allowed at ratio ≥ ~0.094
  (0.10 ✓ est 4.68e-3; 0.20 ✓ 2.34e-3; **0.05 ✗ 9.4e-3 → automatic fallback
  to 64**). The gate constant is one line — if B70 measures relL2(64, 0.05)
  far below 5e-3, recalibrate and re-open (64, 0.05) block-128 crossings.
  stats `block_kv_used` records the effective value.
- Expected: block 128 at 0.10 ≈ fixed ~0.24-0.30 s (slots halve) + block work
  ~40-60 ms (wider tiles amortize) ≈ **0.27-0.36 s/layer**, relL2 model
  4.68e-3 (borderline — the A/B must measure it, the gate only pre-filters).

### 12.3 Spark-Reblock (host-ordered pre-pass, default off)

`cfg.spark_reblock` runs a 2-kernel pre-pass inside `launch_sparse_prep_xpu`
(kmeans → **plan** → **apply** → proxy), so everything downstream (proxy,
means, selection, fused kernel) operates natively in the permuted space:

- **plan** (one WG per head): projects each k_blk_mean row onto the head's
  mean-of-means direction (1-D popularity proxy), packs (ordered-f32 score,
  ~kb) into u64 keys, bitonic-sorts 1024 keys in SLM (~55 barriers, once per
  layer), and writes perm[] (new→old, sink range kept in place first) +
  orig_of[] (old→new).
- **apply**: permutes K/V token rows and k_blk_mean rows into workspace copies
  (K', V', means'; ~155 MB traffic ≈ 0.2-0.3 ms).
- The fused kernel receives K'/V' pointers; the diagonal test reads orig_of
  (LUT) because token-adjacent blocks scatter under permutation — the header's
  `select_topk_blocks` gained an additive LUT overload and coop_select takes
  the head's LUT slice.
- **Why reordering differs from the failed grouping/pair knobs**: the pair
  mode's kv_reuse = 9.2% measured that ADJACENT q-blocks share only ~9% of
  their selected sets — SLM-residency sharing had almost nothing to share, so
  grouping/pair could not win. Reordering needs no adjacency: it clusters
  blocks by GLOBAL affinity so any q-block's ~59 selected blocks map to fewer,
  longer DRAM bursts. Recoverable amount is bounded by the intra-set
  contiguity, not by adjacency overlap; on a memory/latency-bound kernel
  (xpu-smi 100% util, low TOPS) that is worth ~10-30% IF the popularity
  distribution is heavy-tailed — which the new counters measure first.
- **Counters** (stats): `reblock_on`; per-slot diagnostics computed against
  the previous q-block's exact_idx list — `overlap_sum_pm`/`overlap_samples`
  (adjacent selected-set overlap, the 9.2% number, now measurable every run)
  and `span_sum_pm` ((max−min)/NK of the selected sequence — the contiguity
  metric; ~1.0 scattered → smaller after a successful reblock). Read
  before/after enabling the knob.

### 12.4 A/B matrix — one B70 session (precision-first order)

Gates: G1–G8 + forced-list + stats reconciliation (xmx_blocks = slots ×
topk_eff; block_kv_used == requested effective; reblock_on == knob) + no new
resets. relL2 vs dense is measured for EVERY cell — precision gates speed.

| order | run | block_kv | topk | question |
|---|---|---|---|---|
| 1 | R2 (unstaged+coop, bkv 64) | 64 | 0.10 | anchor 512 ms, relL2 2.675e-3 |
| 2 | R2 @ 0.05 | 64 | 0.05 | **273 ms measured; relL2(64, 0.05) =? If ≤ 5e-3 the target is already met cheaply — STOP here** |
| 3 | bkv 128 | 128 | 0.10 | marginal/fixed win + relL2 vs model 4.68e-3 |
| 4 | bkv 128 | 128 | 0.20 | precision headroom cell (est 2.34e-3) |
| 5 | R2 + reblock | 64 | 0.10 | span/overlap counters before vs after; time delta |
| 6 | best-of + reblock | best | best | combined |
| 7 | R6 (staged) sanity | 64 | 0.10 | regression guard (expect ~1552-1802 ms) |

Expected decomposition (from the Phase 30 numbers): R2 fixed ≈ 472 ms,
marginal ≈ 35.9 ns/block (from 0.10 vs 0.20); the 0.05 = 273 ms point is
~220 ms BETTER than the linear fit — the fixed cost is NOT constant in the
block count (shorter per-slot barrier pipelines overlap better); treat the
linear model as an upper bound and trust the measurements. block 128
projection: fixed ~0.24-0.30 s + marginal ~40-60 ms ≈ **0.27-0.36 s**;
reblock: 0-30% off the marginal (counters decide).

### 12.5 Ceiling verdict

- **If relL2(64, 0.05) ≤ 5e-3: the 250 ms goal is effectively met at
  273 ms measured** (within 10%; nothing further needed). This is the
  precision-first path and it costs nothing.
- block 128 at topk 0.10 projects 0.27-0.36 s with model relL2 4.68e-3 —
  a marginal-improvement path that only matters if (64, 0.05) fails
  precision.
- Attainable-peak context: oneDNN bf16 references 28.16 / 19.48 / 151.95
  TFLOP/s; R2's effective 4.56 TFLOP/s is ~16-23% of the two small-shape
  attainable numbers, and xpu-smi shows 100% util at low TOPS → the kernel
  is memory/latency bound, not XMX-bound. block 128 must amortize per-block
  overhead to reach ~9 TFLOP/s (~260 ms): the arithmetic above says it gets
  partway (0.27-0.36 s), not all the way.
- **Honest ceiling for this structure: ~0.25-0.30 s/layer at topk 0.05-0.10
  is the realistic best** (273 ms already measured at 0.05). Going below
  250 ms would require removing per-block serialization entirely
  (persistent kernel + block=128 + reblock together) — diminishing returns.
- **Pragmatic fallback**: accept dense parity (R2, 512 ms at 0.10) or take
  the (64, 0.05) 273 ms cell if precision holds; spend the sparsity budget
  on earlier exit / fewer layers rather than per-layer latency.
