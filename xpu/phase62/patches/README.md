# Phase 62 patches

Phase 62 found the **root cause of the Phase 61 KV parity FAIL** statically and
fixed it, together with the queue/event and divergent-barrier hazards.

Base: the Phase 61 tree sources (identical to Phase 60 final):
`src/dit_perf_opt.cpp` md5 `dd7215aad3be2f8a32b3983374ca4335`,
`include/xpu_dit_perf_opt/dit_perf_opt.hpp` md5 `742bd96e4178a2f6c1cafa5b9b5bfd01`,
`src/xpu_p57_fused_small_test.cpp` md5 `c96ff46acded368c629f35a8b43febad`.

## Files

- `p62_dit_perf_opt_gemm_queue_barrier_fix.patch` — `src/dit_perf_opt.cpp`
  - **PHASE62-F1 (root cause of p61 FAIL: GEMM launch geometry)** —
    `launch_fused_qkv_gemm_tile` computed
    `groups = ceil(total / wg_size) = 336` **work-groups** and launched
    `nd_range<1>(range<1>(groups * wg_size), range<1>(wg_size))`, then
    `out = get_global_id()[0] / wg_size` → max `out` = 335.  With
    `total = R*qkv_combined = 21504` only outputs **0..335** were computed;
    336..21503 of `d_qkv` stayed zero.  `qrow = qkv + h*D` (h=0..55, D=128)
    covers n∈[0,7168): heads 0,1 full, head 2 partial (n<336); `krow =
    qrow + inner` (n≥7168) and `vrow = qrow + 2*inner` (n≥14336) are **all
    zero** → exactly the p61 signature: k/v relL2 1.0 cos 0.0, q norm ratio
    0.22 ≈ sqrt(384/7168).  Fix: launch in output chunks of
    `out_per_launch = kMaxWorkItemsPerLaunch / wg_size = 1536` outputs
    (1536*64 = 98,304 WI == cap) → `ceil(21504/1536) = 14` launches; the
    kernel takes `base + group_id` as the output element.  The wrapper WI
    cap now checks the real per-launch WI (`gemm_out*64` clamped to cap).
  - **PHASE62-F2 (divergent barrier)** — the old `if (out >= total) return;`
    sat **before** `group_barrier(item.get_group())`: any partial work-group
    would diverge.  The guard is replaced by an `active` predicate: all WIs
    of the WG participate in the SLM tree reduce with `acc=0`; only
    `lane==0 && active` writes the output.  (No early return before any
    barrier anywhere in the kernel.)
  - **PHASE62-F3 (queue/event)** — the wrapper now chains the three stages
    with explicit events: `ev_prologue.wait()` before the GEMM,
    `ev_gemm.wait()` before the RoPE, then `ev_prologue/ev_gemm/ev_rope
    .wait()` + `q.wait()` before freeing scratch.  USM kernels have no
    accessor dependencies; on the harness's former out-of-order queue
    (`sycl::queue q;` → B70 `q.is_in_order()==0`) there was no ordering
    guarantee.  (The harness is now in-order too — see the other patch.)
- `p62_harness_inorder_queue_dump_stages.patch` —
  `src/xpu_p57_fused_small_test.cpp`
  - queue is created with `sycl::property::queue::in_order()` (single
    queue / single process / single handle unchanged);
  - new `--dump-stages` flag: prints per-segment nonzero count / maxabs / L2
    norm for `q_out row0`, `k_out row_offset`, `v_out row_offset` and the
    same reference rows.  Zero extra allocation (uses the D2H host copies
    already fetched), a handful of lines, unbuffered.

## NIMNIM P59 diagnosis / `p60-parallel-base-fixes.patch` reconciliation

NIMNIM's `p59-kv-parity` notes (RC1 pre-ConvRot max, RC2 V=K-block) and the
3 new findings **N1/N2/N3** were checked against this tree:

| item | present in our p62 tree? |
|---|---|
| RC1 pre-ConvRot `row_max` | already fixed: prologue pass 4 max is **after** pass 3 ConvRot |
| RC2 V sources K block | already fixed: kernel-3 `vrow = qrow + 2*inner`, `vrow[d]` |
| N1 `reinterpret_cast<local_accessor>` in `wg_sum_reduce` | **absent**: `wg_sum_reduce(nd_item<1>, T* s, T val)` takes a raw `T*`; call sites pass `reduce` directly |
| N2 SLM allocated R× per WG | **absent**: prologue `slm(range<1>(slm_per_wg))`, MLP `slm(range<1>(slm_per_wg))` (unsigned char), final modulate `slm(range<1>(wg_size))` — each WG uses its own slab |
| N3 MLP wrapper aliases `delta_out` as scratch | **absent**: `d_qi8`/`d_qscale`/`d_fc1` are separate `sycl::malloc_device` buffers, freed after `q.wait()` |

So the `p60-parallel-base-fixes.patch` is **not applicable** to this tree
(different base; our tree already contains equivalent fixes).  The patch was
not applied; only the Phase-62 fixes above were.

## Not changed

- host reference (`ref_kv_projection`, `ref_mlp_swiglu`) — untouched;
- validated dense path / default toggles — untouched (only `detail_kernels`
  kernel bodies + the KV wrapper + the harness queue/flags);
- ABI / signatures of `launch_*` and `ref_*` — untouched;
- `include/xpu_dit_perf_opt/dit_perf_opt.hpp` — md5 unchanged
  (`742bd96e…`, doc-only relative to p60).
