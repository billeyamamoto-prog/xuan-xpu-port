# Phase 30 patches — xpu-sparse-attn perf2 integration (item 106)

Perf2 = NIMNIM `xpu-sparse-attn-perf2.tar.gz` (drop 2026-12-23 16:06 UTC; same
content as `/home/node/.orca/bots/nimnim/xpu-sparse-attn/`). It was delivered
as "static analysis + implementation; NOT compiled" (NOTES-IMPL §11). The
working tree `xpu/phase30/work/xpu-sparse-attn/` = pristine perf2 + the port
patch below (no commit).

## 1. `p30_perf2_sycl_port.patch`

Port relative to the pristine perf2 tarball (apply with `-p1` from inside
`xpu-sparse-attn/`), reproducing `xpu/phase30/work/xpu-sparse-attn/`
byte-for-byte. What it changes (all forced by the B70 oneAPI 2026.2.1 build /
GPU gate — the perf2 drop had never been compiled):

1. `include/attn_sparse_xpu.hpp`:
   - `__hip_bfloat16` struct guarded by `XPU_SPARSE_HIP_BF16_DEFINED` (the
     `.cpp` no longer re-defines it; DPC++ device pass: "redefinition of
     __hip_bfloat16").
   - restore the phase 22/27 `ordered_fp16_decode` branch order (perf2
     regressed it; decode(encode(0.0)) was a NaN pattern, mis-ranking proxy
     scores).
   - restore the phase 22/27 `select_topk_blocks` fill-loop guard
     `forced_cnt < topk`.
   - restore the additive host helper `sparse_stats_offset(...)`.
   - `sparse_wg_units`: inline the strided fallback instead of recursing
     ("SYCL kernel cannot call a recursive function").
2. `src/attn_sparse_xpu.cpp`:
   - joint_matrix shims to the oneAPI 2026.2 unified API
     (`joint_matrix_fill/load/store/mad`, `multi_ptr` with explicit address
     space via `jm_ptr<AS>`, layout baked into the A/B tile template
     parameter, no `sub_group` constructor, `get_group_linear_id/range`),
     same as the p27 fix. Adds `jm_load_b_global` (unstaged K/V) and
     `k_in_slm` on `xmx_qk_bf16_impl` / `xmx_pv_bf16_impl` (phase 27 fix #1:
     an SLM pointer loaded as a global multi_ptr is what produced the xe
     reset; perf2 had dropped the flag at all 4 call sites — restored
     `kv_staged`/`true`).
   - `kKvBufs = 2` constant (perf2 used it without defining it).
   - pair body: `kv_base = &smem_kv[0]` declared (was only in the single-slot
     body -> "use of undeclared identifier 'kv_base'").
   - `reinterpret_cast<uint16_t*>(ptr)` for the list pointer (perf2 cast a
     pointer to a 16-bit integer at 2 sites -> "loses information").
   - `__hip_bfloat16(0)` -> `__hip_bfloat16{}` (ambiguous with the stub/oneAPI
     float ctor).
   - restore the `XPU_SPARSE_FORCE_SCALAR` test hook in the launch.
   - SLM: replace the six device-side `local_accessor{range, no_init}` braces
     (do not compile with oneAPI 2026.2 — same fix phases 22/25/27 made) with
     ONE handler-side `local_accessor<unsigned char, 1> smem_slab` sized
     exactly to the resolved layout (131072 pair single-staged, 65536
     unstaged) and sliced in the kernel (byte offsets: single staged
     Q[0,16K) S[16K,32K) O[32K,64K) KV[64K,128K); pair Q[0,16K) O[16K,48K)
     Q1[48K,64K) O1[64K,96K) KV[96K,128K); unstaged Q/S/O 64 KiB). Note: the
     DPC++ runtime SUMS the sizes of every local_accessor kernel argument —
     the first attempt (six accessors with aliases/sentinels) was
     131072+6/176 KiB -> `UR_RESULT_ERROR_OUT_OF_RESOURCES`, process abort,
     and an in-flight xe engine reset (reset 26->28, see `samples/p30_sparse_ab/
     logs/p30_INCIDENT_*`). The slab is exactly 131072 again (phase 27 model).
   - phase 27 fix (7c) re-applied for BOTH bodies: the candidate list is read
     from the workspace `exact_idx` slice (`cand` / `cand_lists[s]`) after the
     thread-0 publish + barrier, not from the smem_o scratch (the pooled-tail
     scratch and O-row init overwrite it: without this, S=128/H=1 gave
     `xmx_blocks=2` (expected 4) and relL2 ~ 1.0; after, `xmx_blocks=4`,
     relL2 2.6750e-3 = phase 27 value).
   - pair-mode stats: write `stats[5] kv_staged = 1`, `stats[7] kv_mode_used = 2`,
     `stats[8] sel_mode`, `stats[9] grouping`, `stats[10] slots_per_wg_used = 2`
     in the pair body (perf2 only wrote them in the single-slot path, so pair
     runs reported 0/0/0).
3. `tests/test_sparse_attn.cpp`: re-apply the phase 22/27 test fixes perf2
   dropped (topk_ratio monotonic direction, NaN quiet-bit round-trip skip,
   f64 reference includes the synthetic tail state). Result: 50/50 PASS
   (perf2 was 47/50).

No other files changed (CMakeLists/BUILD/NOTES-IMPL/DESIGN/BENCHMARK are
perf2 verbatim).
