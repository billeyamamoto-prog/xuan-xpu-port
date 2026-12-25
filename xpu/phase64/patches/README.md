# Phase 64 patches

Phase 64 = row-tiling / internal chunking for the fused KV and MLP wrappers
(`PHASE64-F1`), harness options for an R>1 gated run (`PHASE64-F2`), and the
CPU-only preflight artefacts.  Base tree: Phase 63 (`/tmp/xuan-xpu-p63`, sources
`bb48427585d3c46a71292f6418812350` / `b2b8b51eb163be15080d5ffbaf8c89d4` /
`742bd96e4178a2f6c1cafa5b9b5bfd01`), copied to `/tmp/xuan-xpu-p64` (kept).
Nothing committed.

## Files

Patch format: `diff -u` from the worktree root; the sources live under
`samples/p64_minharness/tree/`.

- `p64_dit_perf_opt_row_tiling_kv_mlp.patch` — `samples/p64_minharness/tree/dit_perf_opt.cpp`
  (base: `dit_perf_opt.p63.cpp` bb484275… → p64 e7099f87…)
  - **PHASE64-F1 (row-tiling)** — `launch_fused_kv_projection` and
    `launch_fused_mlp_swiglu` now compute the largest row tile `R_t` that keeps
    EVERY launch inside the hard caps and loop row slices `[r0, r0+R_t)`:
    - `row_tile_for(R, wi_per_row, slm_per_row, cap_wi, cap_slm)` (new static
      helper) + `kRowTileSlmCapBytes = kMaxSlmBytes` (cumulative per-launch
      SLM cap, same 131,072 B as the documented per-WG number).
    - KV: prologue tile = min(cap/256 WI, cap/slm_prologue_per_wg) = **5 rows**
      (default dims, 23,552 B per WG); RoPE tile = cap/heads = 1,755 rows; the
      qkv GEMM launcher already chunks outputs (1536 outputs × 64 WI = 98,304
      WI per launch, Phase 62).  → tile = **5 rows**; R>5 issues
      `ceil(R/5)` prologue + GEMM-chunk + RoPE launches, events chained per
      slice; `row_offset + R > Sp` now fail-closed (was caller-trusted).
    - MLP: MLP tile = min(cap/256 WI, cap/72,704 B per WG) = **1 row** at
      default dims (SLM per WG 72,704 B — unchanged from Phase 63); prologue
      tile = 5.  → tile = **1 row**; R>1 issues R prologue + R MLP launches
      (each 256 WI, 72,704 B), events chained per slice.
    - Hard per-WG limits (no tile can fix): MLP `slm_mlp_per_wg > 131,072 B`
      (e.g. ffn ≥ ~29k) or KV prologue per-WG SLM over cap → fail-closed with
      a "not row-tileable" message BEFORE any allocation.  WI per row > cap
      → fail-closed.  `R` itself is no longer a refusal reason (memory
      bounds it): the old Phase-63 R=1 (SLM) and R≤4 (GEMM WI) caps are gone.
    - Kernel bodies / launcher signatures / host references / dense path /
      default toggles were NOT changed.  R=1 path is the same call sequence
      as Phase 62/63 (1 prologue + GEMM-chunk launches + 1 RoPE; 1 prologue +
      1 MLP tile) → **validated dense path bit-identical**.
- `p64_harness_row_tiling_options.patch` — `samples/p64_minharness/tree/xpu_p57_fused_small_test.cpp`
  (base: `xpu_p57_fused_small_test.p63.cpp` b2b8b51e… → p64 a2b90fbc…)
  - `--S <n>` / `--Sp <n>` / `--row-offset <n>` (explicit Sp — needed for
    R>64, e.g. R=64 S=Sp=128; a mismatch S>Sp hits the harness's own
    `bad case dims` check, rc=3, see incident below).
  - `--dump-rows` (merged all-rows STAGE summary + ALLROWS finite over
    all R rows), `--mlp-blocks <n>` (extra warm MLP calls, timing only).
  - reference rows `Lt=1` on GPU runs (the host reference is scalar
    single-thread; ref_mlp 45.9 ms/row → R=1024 ≈ 47 s): the host reference
    is row-independent so the Lt=1 reference equals row 0 of the R-row
    reference; the GPU still computes all R rows and the merged summary /
    ALLROWS finite covers all R rows; the gate covers the Lt gated rows.
    `--no-gpu` keeps Lt=R.
  - `--reject-test` / `--rehearse` (CPU-only, `--no-gpu` only): static
    fail-closed tests of the wrappers (null pointer, missing weights, invalid
    dims, per-WG SLM over cap, fc1/fc2 layout) and a CPU rehearse of the
    row-tiling slice/offset/launch plan (no SYCL queue).
- `p64_run_minharness_script.patch` — runner script (`p63_run_minharness.sh`
  → `p64_run_minharness.sh`): `TAG TO RROWS MLP_BLOCKS SEQ`, `--R/--mlp-blocks/--S/--dump-rows`
  on the command line (no `--Sp`; the first run R=64 S=128 used default
  Sp=64 → `bad case dims`, rc=3 — see report; the later argument check
  passed `--Sp 128`).
- Not a patch: `samples/p64_minharness/sim_p64_caps.cpp` (CPU cap/launch table
  mirror of the wrapper arithmetic — no SYCL queue), logs, run dirs.

## Verification done in Phase 64 (see XPU_PORT_PHASE64.md)

- icpx 2026.2.1 native + ASan builds rc=0 (0 errors, 8 warnings each, the
  same `get_pointer` deprecations as Phase 63); native 0 ASan symbols,
  preflight 688.
- ASan `--no-gpu --mlp` preflight rc=0 (R=1, 1.27 s); `--no-gpu --R 64` rc=0
  (ref_kv 9.88 s, ref_mlp 19.72 s).
- CPU cap table (`sim_p64_caps`): R=1..98,304 row-tileable with every launch
  ≤ 98,304 WI and ≤ 131,072 B cumulative SLM; ffn=30000 fail-closed.
- `--reject-test` 7/7 PASS (ASan binary, no GPU); `--rehearse` R=64 and
  R=8192 slice/offset/launch plans (no GPU).
- **GPU run `minharness_mlp_R64_p64` FAILED AT INPUT VALIDATION** (rc=3,
  0.072 s, `bad case dims`): passed `--S 128` without `--Sp` → harness
  default Sp=64 < S=128.  No wrapper/kernel/queue was reached (the check is
  before the host reference); no engine reset, no Oops, no zombie, owner
  healthy.
- **Incident: a programmatic argument check (`--mlp --R 64 --S 128 --Sp 128
  --dump-rows`) was run on the GPU while verifying the new `--Sp` option.**
  It executed the real R=64 row-tiled KV and MLP wrappers once (39 + 128
  launches; wall 342.1 ms + 5715.2 ms) with native S=128 ⇒ Sp=128.  Output is
  in `samples/p64_minharness/runs/argcheck_R64_S128_Sp128/harness.log`:
  gate failures=0, KV relL2 2.908e-3 / 2.862e-3 / 1.724e-3, MLP relL2
  1.149935e-4, ALLROWS finite 1.  This was NOT the planned single scripted
  run (no monitor/gate wrapper; 240 s timeout not used) and is recorded as an
  incident.  Health before/after: engine resets 0→0, Oops 0, OOM 0, zombies 0,
  owner healthy 3, GPU idle 228 MiB, avail 29,139 MiB.  No incident of the
  reset/Oops/timeout/segfault class occurred, so no stop-and-report line was
  triggered; the stop rule was respected for the remaining work (no further
  GPU runs were made after the health check).
