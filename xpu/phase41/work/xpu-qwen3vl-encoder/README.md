# xpu-qwen3vl-encoder

Qwen3-VL **text encoder** (MiniMax-H3 TE, 50 layers) standalone prototype for
Intel Arc Pro B70 — SYCL + optional XMX fast paths. Apache-2.0; public
technical information only. Does not touch the team's `xpu/` paths.

* `DESIGN.md` — architecture, kernel map, memory model, gold-faithful
  numerics (phase 26/36).
* `BUILD.md` — how to build (host / B70 / fast paths / tests).
* `BENCHMARK.md` — benchmark + parity plan, phase 37 gates.
* `NOTES-IMPL.md` — **phase 37**: XMX/oneDNN fast-path analysis
  (recommendation ranking, VRAM arithmetic, κ-based parity model) and the
  B70 verification checklist. Read this before touching the fast paths.
* `ref-from-team/` — Phase 36 report + mmap/ILP patch (verbatim reference).

## Quick orientation

* Default path: gold-faithful fp32 pipeline, scalar/ILP GEMM
  (`TE_GEMM_MODE=scalar|vec|ilp|ilp2|coal`; default scalar; relL2 ~8e-6,
  1.28 s at S=7 with `ilp` — Phase 36).
* Fast path (phase 37/39, EXPERIMENTAL, default off, fail-closed):
  `TE_GEMM_MODE=xmxbf16` — bf16 joint_matrix GEMM, default tile 16×16×16
  (32×64×32 opt-in via `TE_XMX_BF16_32x64=1`: oneAPI 2026.2.1 libigc cannot
  JIT it), weights stay int8 in VRAM. Phase 39 measured relL2 5.9e-4 /
  5.8e-4 / 6.3e-4 at S=7/16/30 (≤ 5e-3 PASS) — the recommended fast path.
* i8 / w8a8 class (`xmxi8`, `i8scalar`): Phase 39 measured relL2
  1.8e-2 / 1.4e-2 / 1.4e-2 (κ ≈ 5.3–6.9 vs the 5e-3 gate) → semantics
  DISQUALIFIED on real weights. `xmxi8` is xfail/fail-closed
  (`TE_XMX_I8_ALLOW=1` to override); `i8scalar` remains as the κ
  measurement tool only.
* Tests: `tests/` — four host test programs + the B70 stepped probe ladder
  (`tests/xmx_inspec_probe.cpp`: one shape per step, guard bands, timeout-
  polled events, stop at first failure); see `tests/README.md`.
* Phase 39 incident analysis, κ verdict and remaining items:
  `NOTES-IMPL.md` §10.
