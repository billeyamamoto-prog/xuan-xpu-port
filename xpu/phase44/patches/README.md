# Phase 44 (item 131) patches

Base: `/tmp/xuan-xpu-p41/snap` + `p41_nimnim_fixes.patch` (NIMNIM TE3, applied
cleanly, -p1) + `xpu/phase42/patches/p42_pipeline_stages.patch` +
`xpu/phase43/patches/p43_real_adapter_idit.patch` (phase 43 state).

| patch | scope | notes |
|---|---|---|
| `p41_nimnim_fixes.patch` | `xpu-qwen3vl-encoder` (7 files) | NIMNIM `p41_nimnim_fixes.patch` (TE3): probe single-type sycl_bf16 mirrors + bit round-trip + NaN canary, `dy*4`, range guards, `test_xmx_p41_repro`, `tests/run_tests.sh` 5/5. Applied **clean** on top of the phase-41 merged TE tree (verified md5-identical to the TE3 delivery). |
| `p44_te3_fixes_and_gate_race.patch` | `xpu-qwen3vl-encoder` (4 files) | **Phase 44 fixes on top of TE3**, see below. |

## Phase 44 fixes (`p44_te3_fixes_and_gate_race.patch`)

1. `tests/test_xmx_p41_repro.cpp` — compiles on B70: add `#include <cstdlib>`
   and `using namespace xpu_qwen3vl;` (TE3 file used `xmx::` / `std::abort`
   without the include/namespace; host `tests/run_tests.sh` build failed
   before this).
2. `tests/xmx_inspec_probe.cpp` — 3 host-side gate bugs in the TE3 probe:
   - `a_bytes` declared twice in `run_step` (second name `a_bytes_est` for
     the pre-launch estimate);
   - pre-launch range check compared the bf16 `w_bytes` (2 B/elem) against
     `g_w.data_bytes` (the int8 weight buffer) — always fails on the very
     first bf16 step. Fixed: `w_i8 (N*K) <= g_w.data_bytes` and, after
     `g_wbf16.make`, `w_bytes <= g_wbf16.data_bytes`;
   - added a step-failure diagnostic (row-band and tile-level relL2, worst
     tile, pointwise sample) — **no extra launches**, only prints on FAIL.
3. `src/sycl_kernels.hpp` — new `for_each_1d_dep(q, total, event dep, fn)`:
   same batching as `for_each_1d` but every launch `cgh.depends_on(dep)`.
4. `src/xmx_fastpath.cpp` — **race fix**: capture the joint_matrix GEMM's
   `sycl::event` and pass it to the unpack via `for_each_1d_dep` in BOTH
   `i8_gemm` and `bf16_gemm_impl`. The probe's default `sycl::queue q;` is
   OUT-OF-ORDER (verified on B70: `is_in_order()==0`) and the encoder
   submits GEMM then unpack without events → on bf16 M=32/N=99200 the
   launch-2 unpack raced the GEMM and 56 tiles (a contiguous window that
   shifts between runs) came out wrong: relL2 8.50e-2 / 2.57e-2 (no reset,
   guards intact). The TE parity driver uses an in-order queue explicitly
   ("the encoder issues dependent kernels without events"), the probe did
   not. Fixed at the source so a default queue is safe too.
5. `tests/sycl_stub/sycl/sycl.hpp` — host stub: add opaque `class event {}`,
   `handler::depends_on(event)`, `queue::submit` returns `event`, so the
   host tests still build with the event-dependency API.

Patch `-p1` applies to the TE tree root (contains `src/`, `tests/`).
