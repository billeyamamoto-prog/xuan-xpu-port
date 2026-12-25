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
* Fast paths (phase 37, EXPERIMENTAL, default off, fail-closed):
  `TE_GEMM_MODE=xmxbf16` (bf16 joint_matrix GEMM, weights stay int8 in VRAM)
  and `xmxi8` / `i8scalar` (xuan-style w8a8 pipeline, int8 joint_matrix or
  scalar GEMM). In-spec tiles only (int8 8×16×32; bf16 32×64×32 / 16×16×16).
  Run `tests/run_tests.sh` (host) and `tests/xmx_inspec_probe.cpp` (B70,
  gated) before enabling.
* Tests: `tests/` — four host test programs + the B70 probe; see
  `tests/README.md`.
