# tests/ — phase 37/39 host parity + B70 probe ladder

## What runs where

| File | Where | What it proves |
|---|---|---|
| `run_tests.sh` | any Linux host (g++ ≥ 9, C++20) | builds + runs all four host tests |
| `test_xmx_tiling.cpp` | host | the EXACT block decode the device kernels use covers every (m,n) once across ALL launches (phase 39 global-id contract, incl. the incident shapes M=8/N=99200 and M=32/N=99200), honors the 98,304 work-item cap via batched launches, fail-closes on out-of-spec shapes; sint32 overflow bound; scratch sizing |
| `test_kernels_oracle.cpp` | host | gold-faithful GEMM family vs double precision; `vec` bit-identical to `scalar`; `ilp`/`ilp2` ≤ 1e-6; w8a8 `launch_gemm_i8_f32` vs double; ConvRot involution (regular Hadamard) |
| `test_xmx_emulation.cpp` | host | the two XMX reference emulations (`xmx_reference.hpp`) vs the module kernels: int8 XMX ≈ w8a8 scalar to ~1e-7; bf16 XMX vs gold oracle per-GEMM eps_G; int8→bf16 exactness (all 256 values); MULTI-LAUNCH shapes pin the phase 39 blkbase fix |
| `test_end_to_end.cpp` | host | synthetic mini-model safetensors → probe → plan/stage → encode S=7/16 in every `TE_GEMM_MODE`; fail-closed fallbacks are bit-exact (xmxbf16→scalar, gated xmxi8→gold-faithful scalar); scalar determinism; w8a8 delta recorded |
| `xmx_inspec_probe.cpp` | **B70 only** (`icpx -fsycl -DTE_ENABLE_XMX_FASTPATH`) | stepped fail-safe ladder (phase 39 rewrite): one shape per step from the smallest known-good, guard bands ≥ 1 MiB verified per step, NaN-canary full-coverage check, timeout-polled host_task marker per step (hung kernel = reported step failure, no infinite wait), unbuffered output, stops at the first failing step. 32x64x32 opt-in only (`TE_XMX_PROBE_32x64=1`), always last |
| `sycl_stub/sycl/sycl.hpp` | host only | minimal SYCL stand-in (serial execution) — never add to a device build's include path |

## Run

```bash
tests/run_tests.sh                      # host (no GPU needed)
# B70, gated, BEFORE anything else:
icpx -fsycl -O2 -std=c++20 -DTE_ENABLE_XMX_FASTPATH -I include -I src \
  tests/xmx_inspec_probe.cpp src/xmx_fastpath.cpp src/sycl_kernels.cpp \
  -o bins/xmx_inspec_probe
# then run bins/xmx_inspec_probe under your gated runner (run_gated_p36.sh style)
```

Ladder env knobs: `TE_XMX_PROBE_TIMEOUT_S` (default 30 s per step),
`TE_XMX_PROBE_32x64=1` (opt-in 32x64x32 step — oneAPI 2026.2.1 libigc is
known to fail JITing it; host-side exception, no reset).

## Phase 39 notes

* The incident (bcs+ccs reset 27→29) was caused by the phase 37 multi-launch
  tile decode using the LOCAL block id without blkbase (both kernel and
  unpack) plus exact-size probe allocations without guard slack. The decode
  is fixed in `src/xmx_fastpath.cpp` and pinned by host tests; the ladder
  makes any repeat a detected canary hit at a named step.
* i8 real-weights semantics are DISQUALIFIED (relL2 1.8e-2/1.4e-2/1.4e-2,
  κ 5.3–6.9 vs the 5e-3 gate): the int8 ladder steps remain for device
  validation only, and `xmxi8` is xfail/fail-closed in the TE.
* xmxbf16 is the recommended fast path (relL2 5.9e-4/5.8e-4/6.3e-4 at
  S=7/16/30); re-probe multi-block bf16 via ladder steps 5 and 7 before
  trusting multi-launch in the TE path.

## What the host tests cannot cover (honest list)

* Compilation and behavior of the joint_matrix kernels (`src/xmx_fastpath.cpp`
  under `-DTE_ENABLE_XMX_FASTPATH`) — the ladder is the compile + runtime
  gate for that; the host tests pin the MATH the kernels must match.
* Hardware fp32-accumulator reassociation inside a tile (bounded ~1e-7, two
  orders below the effects being tested).
* Any performance number.
* `matrix_combinations` member names on the installed 2026.2 headers (the
  matcher compares enum VALUES; if the struct fields differ, that is a
  host-side compile error in `query_caps`, not a device risk).
