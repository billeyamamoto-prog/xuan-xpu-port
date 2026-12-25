# Phase 27 — xpu-sparse-attn NIMNIM perf1 integration + B70 verification (item 102)

Scripts / logs for `XPU_PORT_PHASE27.md`.

## Scripts (`scripts/`)

- `bench_sparse_p27.cpp` — perf1 benchmark driver: one shape per process,
  one in-order queue, device USM + pinned host staging, synthetic data. Modes
  `xmx | scalar | prep`. Prints device info (`local_mem_size`), CPU-side VRAM
  budget before allocation, warm-up (JIT) ms, per-iteration prep/fused/total
  ms, `SparseAttnStats` via `sparse_read_stats()` (magic, xmx_blocks,
  scalar_blocks, slots_done, tail_blocks, kv_staged, prep_mode), exact_cnt
  distribution, finite/NaN/zero/nonzero/rms, optional dense-window reference
  relL2 (`REF_ROWS=N`), and a final `RESULT` line.
  Scalar binary is built with `-DXPU_SPARSE_FORCE_SCALAR` (the p27 patch
  restores that hook in `launch_attn_sparse_xpu`).
- `dbg_prep_dump.cpp` — debug driver (small shapes only, gated): dumps the
  prepared workspace (q/k block means, proxy vs expected block-mean dot),
  output nonzero/rms, full `SparseAttnStats`, exact_cnt / exact_idx.
  Used for the incident (pre-fix hang); use only with a timeout.
- `run_gated_p27.sh` — single GPU job wrapper (pre/post xpu-smi, dmesg
  Engine-reset count, Oops, zombie, healthy-container snapshots; rc 99 on a
  new xe Engine reset, rc 98 on a new zombie; never retries). Same as
  Phase 24/25 wrapper, default OUTDIR `/tmp/xuan-xpu-p27/logs`, timeout 300 s.

## Reproduce (B70)

```bash
source /opt/intel/oneapi/setvars.sh            # oneAPI 2026.2.1 (icpx 2026.2.1)
# working copy: xpu-sparse-attn module from xpu/phase27/snapshot (perf1 + p27 fixes)
icpx -fsycl -O3 -std=c++20 -I <snapshot>/xpu-sparse-attn/include \
     bench_sparse_p27.cpp <snapshot>/xpu-sparse-attn/src/attn_sparse_xpu.cpp \
     -o bins/bench_sparse_xmx
icpx -fsycl -O3 -std=c++20 -DXPU_SPARSE_FORCE_SCALAR -I <snapshot>/xpu-sparse-attn/include \
     bench_sparse_p27.cpp <snapshot>/xpu-sparse-attn/src/attn_sparse_xpu.cpp \
     -o bins/bench_sparse_scalar
# one shape per process, gated, with a timeout (e.g. 60 s sanity / 280 s large):
OUTDIR=/tmp/xuan-xpu-p27/logs timeout 280 bash run_gated_p27.sh \
     p27_xmx_37740_32_128_t010 bins/bench_sparse_xmx xmx 37740 32 128 0.10 2
```

Superbuild: `xpu-superbuild/scripts/phase19_setup_shim.sh` then
`cmake --preset b70` + `make xpu_sparse_attn_host xpu_sparse_attn_test
xpu_sparse_attn_sycl`; `ctest -R xpu_sparse_attn` -> 1/1 Passed.

## Headline results (all gated; after the p27 fixes; reset 24->24 everywhere)

| run (mode) | S,H,D | topk | prep ms | fused ms | total ms | finite | relL2 vs dense | xmx / scalar blocks | slots | kv_staged | reset |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sanity4 xmx | 128,1,128 | 1.0 | 0.100 | 0.254 | 0.354 | yes | 2.6750e-3 | 4 / 0 | 2 | 1 | 24->24 |
| sanity xmx | 256,2,128 | 1.0 | 0.094 | 0.432 | 0.526 | yes | 2.4471e-3 | 32 / 0 | 8 | 1 | 24->24 |
| sanity scalar | 256,2,128 | 1.0 | 0.110 | 4.101 | 4.211 | yes | 2.4471e-3 | 0 / 32 | 8 | 1 | 24->24 |
| xmx | 1,024,32,128 | 0.10 | 0.190 | 6.618 | 6.808 | yes | — | 2,048 / 0 | 512 | 1 | 24->24 |
| xmx | 4,838,32,128 | 0.10 | 0.727 | 25.706 | 26.434 | yes | — | 16,985 / 39 | 2,432 | 1 | 24->24 |
| **xmx** | **37,740,32,128** | **0.10** | **10.299** | **1,464.563** | **1,474.862** | **yes** | — | 1,111,337 / 2,583 | 18,880 | 1 | 24->24 |
| xmx rerun | 37,740,32,128 | 0.10 | 10.274 | 1,464.830 | 1,475.084 | yes | — | 1,111,337 / 2,583 | 18,880 | 1 | 24->24 |
| xmx | 37,740,32,128 | 0.20 | 10.386 | 1,575.147 | 1,585.487 | yes | — | 1,205,557 / 2,763 | 18,880 | 1 | 24->24 |

Comparison: Phase 25 opt (p25 patch) = 1,295.81 ms total at 37,740/topk 0.10
(prep 69.78, fused 1,226.03).  perf1 total is **1.14× slower** (prep 6.8×
faster, fused 1.195× slower).  Dense baseline 0.50 s/layer; goal 250 ms —
neither reached.  VRAM budget 1.193 GiB; xpu-smi peak 415 MiB.

## Incident (reset 23 -> 24)

- `p27_dbg_prep_dump2_128` (pre-fix binary, S=128 H=1) started 15:11:33Z, no
  output for ~8.5 min -> dmesg: `Timedout job ... in dbg_prep_dump`,
  `Faulted Address 0x0000000000000000`, `EngineClass: 5 ccs`, `Engine memory
  CAT error [18]`, `exec queue reset detected` x4, `Engine reset:
  engine_class=ccs ... state=0x289` (t=110178s) -> reset_count 23->24.
  Stopped all GPU work immediately (see `p27_INCIDENT_dmesg_engine_reset.txt`).
- Root cause (static + SPIR-V): perf1 fused kernel called
  `xmx_qk_bf16_impl` / `xmx_pv_bf16_impl` without `k_in_slm=kv_staged`, so
  with `kv_staged=1` an SLM pointer was loaded as a global-space multi_ptr
  (address 0 fault).  Fixed in `p27_sparse_perf1_fixes.patch`; re-verified.
- Two further perf1 bugs fixed: (b) `coop_select_blocks` never copied the
  forced (sink+diagonal) list into `list_out` (R==0 -> uninitialized list ->
  all-zero output, `xmx_blocks=0`); (c) the candidate list aliased `smem_o`
  and was clobbered by the pooled-tail scratch (output == block0-only,
  xmx_blocks=2).
- Pre-fix sanity logs (`p27_sanity_xmx_128...`, `p27_sanity_scalar_128...`,
  `p27_sanity2_xmx_128...`, `p27_sanity3_xmx_128...`, `p27_dbg*`) are kept for
  the record (all-zero / clobbered outputs, no reset except dbg2).

## Logs (`logs/`)

`<label>_{pre,output,post}.txt` for every gated run, plus
`p27_host_tests.txt` (44/44), `p27_superbuild_sparse.txt`,
`p27_ctest_list.txt`, `p27_ctest_all.txt`, `p27_spv_audit.txt`,
`p27_INCIDENT_dmesg_engine_reset.txt`, `p27_b70_state_after_incident.txt`,
`p27_b70_state_final.txt`.

B70 `/tmp/xuan-xpu-p27` was removed after copying all logs back (task
requirement).  No commit.
