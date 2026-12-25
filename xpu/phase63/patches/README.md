# Phase 63 patches

Phase 63 did the static review + compile/preflight of **MLP kernel-4**
(`launch_fused_mlp_swiglu_tile` + `launch_fused_mlp_swiglu`) on top of the
Phase-62 validated tree (`/tmp/xuan-xpu-p62`, sources md5
`977e243c932e22aec2cfde4a5a348a38` / `742bd96e4178a2f6c1cafa5b9b5bfd01` /
`b2b8b51eb163be15080d5ffbaf8c89d4`), then ONE gated native MLP+KV R=1 run on
B70.

## Files

Patch format: `diff -u` / `git apply -p1` from the worktree root (paths
`samples/p62_minharness/tree/...` → `samples/p63_minharness/tree/...`);
verified: applying to the p62 tree reproduces `bb484275…`.

- `p63_dit_perf_opt_mlp_cap_slm_wgmax.patch` — `src/dit_perf_opt.cpp`
  (base: `samples/p62_minharness/tree/dit_perf_opt.cpp` 977e243c… →
  `samples/p63_minharness/tree/dit_perf_opt.cpp` bb484275…)
  - **PHASE63-M1 (SLM-inclusive fail-closed cap)** —
    `launch_fused_mlp_swiglu` checked only WI (`R*256`); the MLP kernel
    allocates one SLM slab per WG (`ffn*4 + ffn + g*4 = 72,704 B` at default
    dims) and the prologue `(256 + hidden + g)*4 = 23,552 B` — so the real
    per-launch limit is ALSO SLM: `floor(131072 / 72704) = 1` → **R=1** at
    default dims.  The wrapper now fails closed (before any allocation) if
    `R * slm_per_wg > kMaxSlmBytes` (either kernel), with a message naming
    the SLM bytes; the WI check kept.
  - **PHASE63-M1b (fc1/fc2 layout guard)** — the kernel maps `w_gate =
    wfc1[0:ffn]`, `w_up = wfc1[ffn:2ffn]` (`w_up = wfc1 + ffn*hidden`,
    `w_up_scale = wfc1.scale + ffn`), `w_down = wfc2` `[hidden, ffn]`.  The
    wrapper now checks the caller's `DitLayerWeights` layout
    (`wfc1.N == 2*ffn && wfc1.K == hidden`, `wfc2.N == hidden && wfc2.K ==
    ffn`) and fails closed on mismatch (p62 tree silently trusted it).
  - **PHASE63-M2 (explicit event chaining)** — the MLP wrapper now chains
    `ev_prologue -> ev_mlp` explicitly (`ev_prologue.wait()` before the MLP
    tile, `ev_mlp.wait()` + `q.wait()` before freeing `d_qi8`/`d_qscale`),
    the same USM-ordering contract as the Phase-62 KV wrapper.  (The harness
    queue is in-order since Phase 62, but the wrapper no longer relies on
    that.)
  - **PHASE63-M3 (WG-parallel rowwise max)** — the p60 MLP kernel's
    `row_max` was a **lane-0 serial scan of all ffn=14336 floats** (the only
    serial stage of the kernel).  It is replaced by the same WG max reduce
    the validated prologue pass-4 uses: `wg_max_reduce(item, gbuf, pmax)`
    (256 WIs, SLM `gbuf`, lane 0 holds the max, broadcast after
    `group_barrier`).  Numerically identical (max over the same values).
  - **PHASE63-M4 (dead scratch removed)** — `d_fc1` (`__hip_bfloat16`,
    `R*2*ffn` = 1.6 MB at R=1) was allocated and freed but **never used**
    (the kernel does the fc1 GEMM itself from `d_qi8` into SLM).  Dropped;
    only `d_qi8`/`d_qscale` remain.
- `p63_harness_unchanged.txt` — the harness
  (`src/xpu_p57_fused_small_test.cpp`, md5 b2b8b51e…) is **unchanged** from
  Phase 62: it already has `--mlp` and `--R 1`, unbuffered stdout, in-order
  queue, pointer audit, `--dump-stages`, stage budgets, SIGINT drain.
  (The only harness-side change is the runner script `p63_run_minharness.sh`
  which adds `--mlp` to the native command line and a 180 s timeout.)
- CPU replica (new file, not a patch): `samples/p63_minharness/sim_p63_replica.cpp`
  (host-only semantics replica of the MLP kernel-4 → confirms the kernel
  arithmetic equals the host reference: relL2 0.0, nz 5376/5376, maxabs 4320).

## Static review result (MLP kernel-4, p62 tree)

| item | finding |
|---|---|
| one-WG-per-row parallel | **YES** — `nd_range<1>(R*256, 256)`, one 256-WI group per row (P60 parallelization); `wid = group_id`, `lid = local_id`. Not the bot-2 serial `nd_range<1>(R,1)` version. |
| C4 (SwiGLU materialized, ConvRot before quant) | **present** — step 1 gate/up GEMM + SwiGLU → `sw[ffn]` SLM; step 2 ConvRot butterfly per `g` on `sw`; step 3 max; step 4 `nearbyint` quant half-even clamp ±127; step 5 down GEMM → pure delta. |
| V gather / ConvRot / quant / down GEMM | correct offsets: `w_gate = wfc1[0:ffn]`, `w_up = wfc1 + ffn*hidden`, `w_up_scale = wfc1.scale + ffn`; `w_down = wfc2`, per-row `w_down_scale[c]`; `ar = act_i8 + wid*hidden`, `as = act_scale[wid]`. |
| per-row AdaLN `mr < 0` | handled in the prologue (`if (mr < 0) { rowbuf=0; qi8=0; qscale=1; return; }`) — host ref matches (dst=0, qscale=1, qi8=0). The MLP kernel's `x_residual` param is unused (pure delta; caller applies the gated residual). |
| SLM ≤ 131,072 | `72,704 B` per WG at default dims (`ffn*4 + ffn + g*4`) — **OK**, and because it is per WG the **cumulative** `R * 72,704` crosses 131,072 at R=2 → **R=1 only** at default dims (PHASE63-M1 now enforces). |
| WI cap ≤ 98,304 (R=1) | `R*256 = 256` WI for the MLP tile, prologue `256` — OK. R≤384 by WI alone, but SLM caps R=1. |
| event chain / in-order queue | p62 tree: only `q.wait()` after the MLP tile (no explicit events); the harness queue is in-order since p62. PHASE63-M2 adds explicit `ev_prologue`/`ev_mlp` chaining. |
| active-predicate guard | not needed here (the only `return` is `if (wid >= R)` with `R` rows × 256 WIs → never triggers; no barrier is reachable before it — the same shape as the prologue's `if (wid >= R) return;`). |
| SLM layout | `unsigned char slm[72,704]`: `sw` f32 `[ffn]` + `sq` i8 `[ffn]` + `gbuf` f32 `[g]`; offsets: `sw = base`, `sq = (int8_t*)(sw + ffn)`, `gbuf = (float*)(sq + ffn)` — no overlap (57344 + 14336 = 71680, then 1024 B). |
| SLM per WG (not R× per WG) | `local_accessor<unsigned char,1> slm(range<1>(slm_per_wg))` — one slab per WG. |

## What was NOT changed

- host reference `ref_mlp_swiglu` / `ref_kv_projection` — untouched;
- validated dense path / default toggles (`P10_USE_FUSED_*` default off) —
  untouched (only `detail_kernels` kernel body + MLP wrapper);
- ABI / signatures of `launch_*` / `ref_*` — untouched;
- `include/xpu_dit_perf_opt/dit_perf_opt.hpp` — md5 unchanged
  (`742bd96e4178a2f6c1cafa5b9b5bfd01`);
- harness `src/xpu_p57_fused_small_test.cpp` — md5 unchanged
  (`b2b8b51eb163be15080d5ffbaf8c89d4`);
- bot-2 / NIMNIM original files — read-only, untouched;
- p62 tree `/tmp/xuan-xpu-p62` — untouched (kept).
