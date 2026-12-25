# Phase 27 patches — xpu-sparse-attn perf1 integration (item 102)

These patches are relative to the Phase 26 snapshot (`xpu/phase26/snapshot/`).
They were applied to the working copy `xpu/phase27/work/xpu-sparse-attn/`
(= `xpu/phase27/snapshot/xpu-sparse-attn/`), which is what was built and tested
on the B70.  **No commit** — this tree is not in git history.

## 1. `p27_perf1_import.patch` (phase26 → NIMNIM perf1 drop)

Replaces the Phase 26 module files with NIMNIM's `xpu-sparse-attn` perf1
delivery (`/home/node/.orca/bots/nimnim/xpu-sparse-attn/`, tarball
`xpu-sparse-attn-perf1.tar.gz`, NOTES-IMPL §10).  Files changed:
`include/attn_sparse_xpu.hpp`, `src/attn_sparse_xpu.cpp`,
`tests/test_sparse_attn.cpp`, `DESIGN.md`, `BENCHMARK.md`, `NOTES-IMPL.md`.
New API surface: cooperative top-k selection (`coop_select_blocks`), K/V SLM
double-buffer + prefetch (`kv_staged`, 128 KiB SLM layout gated on
`local_mem_size >= 131072`, 64 KiB unstaged fallback), two-kernel prep
(`sparse_kmeans_kernel` + `sparse_proxy_kernel`, q_mean normalized on every
thread), 256-byte `SparseAttnStats` at the workspace tail (`+256 B` in
`sparse_workspace_bytes`), `sparse_read_stats()`.

## 2. `p27_sparse_perf1_fixes.patch` (perf1 → p27 patched)

Minimal compile/legacy fixes so the perf1 revision builds with oneAPI 2026.2.1
`icpx -fsycl` and keeps the Phase 22 host-test fixes the perf1 test revision
dropped:

1. `attn_sparse_xpu.hpp`: after defining `struct __hip_bfloat16`, define
   `__hip_bfloat16__` (guard macro) so the `.cpp`'s own guarded re-definition
   is skipped (perf1 fails with *redefinition of `__hip_bfloat16`*).
2. `attn_sparse_xpu.hpp`: restore the Phase 22 `ordered_fp16_decode` branch
   order (inverse of `ordered_fp16_encode`; perf1's decode made
   `decode(encode(0.0f)) = 0x7fff` NaN and mis-ranked
   `select_topk_blocks`).
3. `attn_sparse_xpu.hpp`: restore the Phase 22 `select_topk_blocks` fill-loop
   guard (`forced_cnt < topk`) — perf1 rewrote forced (sink/diagonal) entries
   when they already filled topk.
4. `attn_sparse_xpu.hpp`: additive host helper `sparse_stats_offset(...)`
   (byte offset of the 256-byte stats block = `workspace_bytes - 256`).
5. `attn_sparse_xpu.cpp`: define the missing `kKvBufs = 2` constant (perf1
   used it in the kernel's SLM accessor range without defining it).
6. `attn_sparse_xpu.cpp`: joint_matrix shims rewritten to the oneAPI 2026.2
   **unified** API (`sycl::ext::oneapi::experimental::matrix::joint_matrix_fill
   / joint_matrix_load / joint_matrix_store / joint_matrix_mad`, multi_ptr with
   explicit address space, layout baked into the A/B tile template parameter,
   no `sub_group` constructor, `get_group_linear_id/range`), same shims the
   Phase 22/25 build proved compile.  Call sites now dispatch the B-tile load
   to SLM (`jm_load_b`) or global (`jm_load_b_global`) via the `k_in_slm`
   argument of `xmx_qk_bf16_impl` / `xmx_pv_bf16_impl`.
7. `attn_sparse_xpu.cpp`: **the reset root-cause fix** — the fused kernel was
   calling `xmx_qk_bf16_impl(..., nullptr)` / `xmx_pv_bf16_impl(..., nullptr)`
   without passing `k_in_slm`, so with `kv_staged=1` (B70
   `local_mem_size=131072`) the XMX B-tile load read an **SLM** pointer as a
   **global-space** multi_ptr → xe fault (Faulted Address 0x0) / ccs hang /
   Engine reset.  Both call sites now pass `/*k_in_slm=*/kv_staged`.
   (Scalar path unaffected: it uses plain pointer indexing.)
   SPIR-V audit (device BC → llvm-spirv, SPV_KHR_cooperative_matrix) confirms
   5 Workgroup (class 4) vs 2 CrossWorkgroup (class 5) CooperativeMatrixLoadKHR.
7b. `attn_sparse_xpu.cpp` `coop_select_blocks`: **publish the forced list**.
   perf1 enumerated the forced (sink + diagonal) blocks into `forced[]` only
   and never copied them to `list_out`; Phase 4 writes only
   `list_out[forced_cnt + at]`.  When `R = topk - forced_cnt == 0` (small NK
   with sink/diagonal filling the whole topk budget) nothing was written →
   `sel_list[0..cand_cnt)` was uninitialized smem_o scratch → garbage kb →
   `klen <= 0` → every block skipped → `xmx_blocks == 0`, all-zero output.
   Fix: `if (tid == 0) { ... *cnt = fcnt; for (i < fcnt) list_out[i] =
   static_cast<uint16_t>(forced[i]); }`.
7c. `attn_sparse_xpu.cpp` fused kernel: **candidate list clobbered by the
   tail scratch**.  `sel_list` aliases `smem_o` (scratch borrowed from the O
   region), but the pooled-tail phase uses the same `smem_o` region as its
   reduction scratch (`smem_o[tid] = my_max`, max/sum trees, `tail_vec`
   publish) BEFORE O init — it overwrote the list before the exact-block loop
   read it: small-shape `sel_list[0..2)` became {0,0}, both iterations ran
   block 0, `xmx_blocks=2` (not 4) and output == block0-only attention.  Fix:
   keep the candidate list in the workspace `exact_idx` slice (device global
   memory, written by thread 0, then `it.barrier()`), read it via `cand`
   everywhere after selection; the smem_o scratch is used only by the
   cooperative selection itself.  (Workspace layout unchanged; `exact_idx` was
   already reserved.)
8. `attn_sparse_xpu.cpp`: `local_accessor` arguments moved handler-side.
   `attn_sparse_fused_xmx_kernel` and `sparse_proxy_kernel` no longer
   construct `local_accessor{range, no_init}` inside the kernel body (does
   not compile with oneAPI 2026.2 — same fix Phase 22/25 made for the fused
   kernel); `launch_attn_sparse_xpu` submits a command group with 4
   `local_accessor{range, h}` (the 4th range = `kKvBufs*kKvBufElems` when
   `kv_staged`, else 1 → unstaged 64 KiB path) and `launch_sparse_prep_xpu`
   creates the `smem_qm` accessor in its command group.  The static_assert
   for the 64 KiB layout is kept; the 128 KiB staged layout is checked by
   `static_assert(kSlmStagedBytes == 131072)`.
9. `attn_sparse_xpu.cpp`: restore the `XPU_SPARSE_FORCE_SCALAR` test hook in
   `launch_attn_sparse_xpu` (perf1's `sparse_xmx_available` lost it, so the
   scalar test binary silently ran XMX); restore `__hip_bfloat16{}` zero
   default instead of `__hip_bfloat16(0)` (ambiguous int conversion on
   DPC++ 2026.2).
10. `tests/test_sparse_attn.cpp`: restore the Phase 22 test fixes perf1
    dropped: NaN patterns skipped in the bf16 round-trip sweep (quiet bit
    set), `topk_ratio_for_relL2` monotonicity direction (ratio(0.01) >=
    ratio(0.05)), and the f64 reference includes the synthetic tail state
    (`tail_m`, `tail_l`, `tail_vec`) the pipeline already includes.
    Result: 44/44 PASS (perf1 was 41/44 before).

## 3. `p27_superbuild_stub_sycl_depends_on.patch` (host-stub compat)

`xpu-superbuild/common/sycl/sycl.hpp` host stub: add `#include <vector>` and
`handler::depends_on(const event&)` / `depends_on(const std::vector<event>&)`
no-ops, so `xpu_sparse_attn_host` / `xpu_sparse_attn_test` build under the
superbuild's `b70` preset (host targets compile against the stub).  The real
SYCL device build does not use the stub.

## Patch-chain verification (local, no GPU)

- `p27_perf1_import.patch` applied with `git apply -p1` to a copy of the
  Phase 26 module (`xpu-sparse-attn/...`) reproduces NIMNIM's perf1 drop
  byte-for-byte (include/attn_sparse_xpu.hpp, src/attn_sparse_xpu.cpp,
  tests/test_sparse_attn.cpp, DESIGN.md, BENCHMARK.md, NOTES-IMPL.md).
- `p27_sparse_perf1_fixes.patch` applied on top of that reproduces
  `xpu/phase27/snapshot/xpu-sparse-attn/` byte-for-byte (3 files).
- `p27_superbuild_stub_sycl_depends_on.patch` = diff of
  `xpu-superbuild/common/sycl/sycl.hpp` phase26 -> phase27 snapshot.

## Verification on B70 (oneAPI 2026.2.1, dnnl 2026.1.1)

- `icpx -fsycl -O3 -std=c++20` host test: `passed=44 failed=0`
  (`samples/p27_sparse_perf/logs/p27_host_tests.txt`).
- superbuild b70 preset (`cmake --preset b70`, shim via
  `scripts/phase19_setup_shim.sh`): `xpu_sparse_attn_host`,
  `xpu_sparse_attn_test`, `xpu_sparse_attn_sycl` all BUILT; `ctest -R
  xpu_sparse_attn` 1/1 Passed (`samples/p27_sparse_perf/logs/p27_superbuild_sparse.txt`).
- **GPU (before the fixes)**: sanity runs (S=128 H=1 D=128, topk 1.0, xmx +
  scalar) launched, finite=yes, rc=0, reset 23→23, but output was all-zero
  (`xmx_blocks=0` in the bench driver; a dbg driver showed `xmx=4`).  A
  follow-up dbg run hung 8.5 min and produced a **new xe Engine reset
  (reset_count 23→24)** (ccs Timedout job + Faulted Address 0x0 + CAT error;
  see `samples/p27_sparse_perf/logs/p27_INCIDENT_dmesg_engine_reset.txt`).
- **GPU (after fixes 7 / 7b / 7c, re-built binaries, SPIR-V audit)**: gated
  runs all PASS, finite, reset 24→24, Oops 6→6, 0 zombie, owner healthy 3:
  S=128/H=1 xmx relL2 2.6750e-3 (xmx_blocks=4, kv_staged=1, prep_mode=1);
  S=256/H=2 xmx relL2 2.4471e-3 (32 blocks) and scalar same relL2
  (scalar_blocks=32); S=1,024/H=32/topk0.10 6.808 ms; S=4,838 26.434 ms;
  S=37,740 topk 0.10 **1,474.862 ms** (prep 10.299 + fused 1,464.563; rerun
  1,475.084), topk 0.20 1,585.487 ms.  Stats reconcile exactly to
  slots_done×topk_eff (1,113,920 = 18,880×59).  perf1 total is 1.14× SLOWER
  than Phase 25 opt (1,295.81 ms); prep is 6.8× faster (10.30 vs 69.78 ms),
  fused is 1.195× slower.  See `XPU_PORT_PHASE27.md` §4.3.
