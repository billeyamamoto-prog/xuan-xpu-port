# Phase 80 patches — xuan → Intel XPU, item 290

Tree: `/tmp/xuan-xpu-p80` (cp -a of `/tmp/xuan-xpu-p79`; p79/p78/p77/p76/p75 untouched; no commit).
Source changed: `src_p80/p10_long_dit_p79.cpp` → `src/p10_long_dit.cpp` (md5
`ef906d29146247b0b3adb9c3d3725062` → `6689746781c824bbe706d2a7d57fd57a`). `dit_perf_opt.cpp`
(`a479952b…`), `dit_perf_opt.hpp` (`e50d9d3d…`), `p11_attn_micro.*`, `xpu_i8_gemm.cpp`,
`p6_dit.cpp`, `p5_dit_run.cpp`, `fused_prologue_esimd.cpp` are unchanged (p79 values).

## Files

| patch | from → to | md5 (before → after) | size |
|---|---|---|---|
| `p80_p10_long_dit_mlp_delta_fix.patch` | p79 `p10_long_dit.cpp` → p80 `p10_long_dit.cpp` | `ef906d29146247b0b3adb9c3d3725062` → `6689746781c824bbe706d2a7d57fd57a` | 88 lines, 2 hunks |

Tree copies (reference, in `samples/p80_fused_mlp_p10/tree/`): `p10_long_dit_p79.cpp` (before),
`p10_long_dit_p80.cpp` (after), `p80_build_p10.sh`, `p80_run_cell.sh`, `p80_run_gate.sh`,
`p80_launch.sh`, `p80_patch.py`, `p80_latent_cmp.py`.

## p80_p10_long_dit_mlp_delta_fix.patch (semantics)

**Bug (full-shape only, masked by the tiny gate where S == R == 128):** `P10Ws::delta` is a
`[R, hidden]` per-chunk buffer (`p10_ws_alloc`: `R * HIDDEN * 2` bytes = 88.1 MB at R=8192). The
Phase-76 fused-MLP integration called the wrapper with `delta_out = w.delta` inside the chunk
loop (the wrapper writes its PURE delta into `delta_out[0..rows)` for the chunk, `row_offset`
only steers the `mod_row` lookup), and then applied
`gated_residual_p5(w.delta + r0 * HIDDEN, gate_mlp, w.mod_row + r0, w.x + r0 * HIDDEN, rows, ...)`
in a separate loop over the chunks:

- for `r0 > 0` (chunks 1..4 at S=37,740, R=8,192) this reads **past the `[R, hidden]`
  allocation** — up to row 37,739 of an 8,192-row buffer, i.e. a ~159 MB out-of-bounds read of
  stale/uninitialised USM memory (garbage residual → NaN propagation); and
- chunk 0's residual was fed the **last** chunk's delta, because every chunk call overwrote
  `w.delta[0..rows)`.

This is the root cause of the Phase-79 full-shape 1-step video NaN (524,352 NaN / 3,584,256,
`finite=False`; audio relL2 4.06) — **not** the KV path (fused KV writes `kf/vf` at
`row_offset` correctly; it was only slow: 131.7 s vs 3.6 s dense). The tiny gate (S=128=R, one
chunk) never reached `r0 > 0`, so `w.delta` happened to be `[S, hidden]` there and the gate
passed (delta relL2 2.84e-4).

**Fix (minimal, integration only):**

1. Inside the `if (fused_mlp)` chunk loop, after each `launch_fused_mlp_swiglu(...)` call,
   apply the validated `gated_residual_p5(w.delta, gate_mlp, w.mod_row + r0, w.x + r0 * HIDDEN,
   rows, HIDDEN, q)` to **this chunk's** delta (`dsrc = w.delta`, `[rows, hidden]`) — exactly
   the validated dense MLP sequence (`fc2 GEMM -> gated_residual_p5` per chunk); the
   post-loop residual loop and `use_fused_delta` are removed.
2. Opt-in parity gate (`P10_FUSED_PARITY_GATE=1`, default off): the dense reference
   `p10_dense_mlp_pass(bw, w, q, dd)` is computed once per layer into `dd [S, hidden]`
   (allocated only when the gate is on), and each chunk is compared
   `p10_buf_relL2(q, w.delta, dd + r0 * HIDDEN, rows * HIDDEN, 1)` (relL2 ≤ 3e-3, nonfinite 0);
   the log line keeps the old prefix and adds `chunk_rows=r0..r0+rows`. On FAIL the dense
   `dd` slice is used for that chunk's residual and `g_fused_state_ok = false` disables the
   fused toggle for the remaining layers (same fail-closed semantics as before).
3. Fail-closed preserved: wrapper `false` → `mlp_ok = false`, `g_fused_state_ok = false`,
   `g_fused_abort = true` → `p10_forward` aborts (unchanged).

**Default-off dense path: untouched** — the diff is only inside `if (fused_mlp) { ... }`
(lines 785–834 of `p10_long_dit_p80.cpp`; the branch opens at line 776 and the dense `else`
branch starts at line 835); no change to the `else` (dense MLP) branch, KV/Q passes, final layer,
workspace sizes, gate thresholds, launch caps (≤98,304 WI) or SLM (≤131,072 B). No new
kernels; the wrapper's WI/SLM numbers are identical to p79.

**Safety invariants checked statically (full p10, R=8192, warm route P68_OPT_FAST/TILE=1,
P71_OPT_PAR=1, P68_OPT_WARMUP=1, P69_MLP_SLM_CAP=131072):** wrapper row-tile `rt=64`
(128 tiles/chunk), one launch = `rt*256 = 16,384 WI` prologue / epilogue (≤ 98,304), SLM per
launch `rt*max(2,048, 1,024) = 131,072 B` (≤ 131,072, exactly the cap), oneDNN GEMMs M=64
(no SYCL WI cap). The row-tile is what makes the MLP 12.9× slower than dense (weights re-read
per tile: 148 GB/layer, 7.4 TB/forward) — see the Phase-80 report.

## Not changed

`dit_perf_opt.cpp`/`.hpp` (p79), `p11_attn_micro.*`, `xpu_i8_gemm.cpp`, `p6_dit.cpp`,
`p5_dit_run.cpp`, `fused_prologue_esimd.cpp`, `adaln_xpu.cpp`, all `attn_*` sources. No commit.
