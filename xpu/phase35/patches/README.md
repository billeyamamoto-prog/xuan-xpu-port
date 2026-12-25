# Phase 35 patches — xpu-sparse-attn perf3 integration (item 113)

Perf3 = NIMNIM `xpu-sparse-attn-perf3.tar.gz` (drop 2026-12-23 18:36 UTC; same
content as `/home/node/.orca/bots/nimnim/xpu-sparse-attn/`). Working tree
`xpu/phase35/work/xpu-sparse-attn/` = pristine perf3 + the patch below (no commit).

## p35_perf3_sycl_port_and_fixes.patch

Apply with `-p1` from inside the pristine `xpu-sparse-attn/` root (paths a/… b/…).
Reproduces `xpu/phase35/work/xpu-sparse-attn/` byte-for-byte. 3 files:
include/attn_sparse_xpu.hpp, src/attn_sparse_xpu.cpp, tests/test_sparse_attn.cpp.

### A. Port fixes forced by the oneAPI 2026.2.1 build / phase-22..30 regressions
1. `XPU_SPARSE_HIP_BF16_DEFINED` guard on the header `__hip_bfloat16` (no
   second definition in the .cpp) — oneAPI 2026.2 device pass.
2. `ordered_fp16_decode` branch order restored (decode(encode(0)) must not be
   a NaN pattern).
3. `select_topk_blocks` fill loop guarded by `forced_cnt < topk`; the LUT
   overload (17 args) was declared after its call site and was shadowed by
   the 13-arg overload → renamed `select_topk_blocks_lut` (defined first) and
   the legacy call site uses it.
4. `sparse_stats_offset(...)` additive host helper restored.
5. `sparse_wg_units` strided fallback inlined (no recursion in a SYCL kernel).
6. joint_matrix shims on the oneAPI 2026.2 unified API
   (`joint_matrix_fill/load/store/mad`, `multi_ptr` address-space cast,
   layout baked into the A/B tile types, `get_group_linear_id/range`), plus
   `jm_load_b_global` and `k_in_slm` on `xmx_qk_bf16_impl/xmx_pv_bf16_impl`
   (perf3 dropped the parameter entirely → an SLM pointer would have been
   loaded as a global multi_ptr = the phase-27 reset class).
7. `kKvBufs = 2`; pointer→uint16_t casts fixed at 2 sites; `kv_base` declared
   in the pair body; `__hip_bfloat16(0)` → `__hip_bfloat16{}`.
8. `XPU_SPARSE_FORCE_SCALAR` test hook restored in the launch.
9. Handler-side `local_accessor`s (oneAPI 2026.2 cannot brace-init them in
   device code): `smem_qm` for the proxy kernel (both call sites), the
   reblock-plan slab (8,192 + 4·kMaxD B), and the single fused slab.
10. `coop_select_blocks`: `forced_cnt`/`R` locals restored (perf3 referenced
    them without declaring).
11. `sparse_reblock_plan_kernel` slab declared handler-side; the plan/apply
    chain keeps `depends_on` links.

### B. Perf3 correctness fixes (found by the B70 A/B on synthetic data)
12. **Slab byte budget** — `kSlabKvBuf` was `2*2*kKvBufElems` (= 65,536 B;
    kKvBufElems is already bytes-worth of K+V bf16 = 32 KiB) → `kSlabStaged`
    was 196,608 B (static_assert failure; had it launched it would have
    been a >128 KiB SLM OUT_OF_RESOURCES → xe reset). Fixed to
    `2*kKvBufElems` (32 KiB) → staged/pair exactly 131,072 B, unstaged 64 KiB.
13. **Block-128 P operand** — the XMX/scalar PV call always used
    `kBlockTokens` (64) as the P row stride; block 128 writes P rows at
    `tid*128` in `p_buf` → relL2 0.48 at topk 1.0 (all blocks exact).
    Now `p_ld = bkv`, and the unstaged P pointer is `p_buf` (bk128) or the
    in-place S view (bk64), not the raw `smem_s` float bytes (perf3 dropped
    the P pointer entirely → garbage for unstaged blocks).
14. **Host-side unstaged slab size** was `off_kv_h + kSlabO` — off_kv_h
    already contains O → 64 KiB became 96 KiB (block 64) / 128 KiB (bk128)
    → WG residency halved → fused 569 ms instead of ~512 (measured; the
    phase-30 build re-run on the same B70 gives 511.9 ms). Now
    `slab_bytes = off_kv_h` for unstaged (compile-time `kSlabUnstaged`
    65,536 for block 64, 98,304 for block 128).
15. **Spark-Reblock prep carve was 512 B early** — the prep launch forgot to
    advance `base` past `v_scale` (+ optional global_mean_q) before
    `base_end`, so perm/orig_of landed 512 B before the launch side's
    layout: perm was all-zero and apply scattered rows through a zero LUT →
    rms 1.26e35 / NaN (reblock ON, S=128 and S=1024). Fixed by advancing
    `base` exactly like the launch side; reblock now reproduces the
    non-reblock relL2 on small shapes (2.4951e-3 at S=128 topk 1.0).
16. **Diagnostics cost** — perf3's Phase-33 overlap/span block ran an
    O(topk²)=3,481-dependent-load SERIAL loop in thread 0 per slot and cost
    ~660 ms at S=37,740 (fused 511 → 1,171 ms). WG-parallel now: thread i
    checks membership in prev[], SLM atomic for the overlap count, thread 0
    reduces min/max over the SLM array (the extra barriers add ~4 ms).
    `span_orig_sum_pm` (stats[21]) = the original-block-space span, WG-parallel.
17. **New stats fields** (port, additive; struct still 256 B):
    `selected_tokens` (sum of klen of exact blocks, stats[19]), `tail_tokens`
    (stats[20]), `span_orig_sum_pm` (stats[21]); `block_iters` (stats[13]) is
    now also written by the single-slot path (= xmx+scalar). `tail_blocks`
    keeps the phase-30 (block count) semantics.
18. `sparse_reblock_plan_kernel`'s hole in the plan output for sink blocks
    is fine (perm[j]=j for sink j) — no change.

### C. Tests
19. tests/test_sparse_attn.cpp: re-apply the phase 22/27 test fixes perf3
    dropped (topk_ratio monotonic direction, NaN quiet-bit round-trip skip,
    f64 reference includes the tail state). Result 58/58 PASS (perf3 pristine
    was 47/50 + 8 new phase-33 checks = 55/58).

Not changed: NOTES-IMPL.md/BENCHMARK.md/DESIGN.md/BUILD.md/CMakeLists.txt
(perf3 verbatim).
