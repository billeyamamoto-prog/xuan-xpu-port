# tests/ — phase 37 host parity + B70 probe

## What runs where

| File | Where | What it proves |
|---|---|---|
| `run_tests.sh` | any Linux host (g++ ≥ 9, C++20) | builds + runs all four host tests |
| `test_xmx_tiling.cpp` | host | the EXACT block decode the device kernels use covers every (m,n) once, honors the 98,304 work-item cap via batched launches, fail-closes on out-of-spec shapes; sint32 overflow bound; scratch sizing |
| `test_kernels_oracle.cpp` | host | gold-faithful GEMM family vs double precision; `vec` bit-identical to `scalar`; `ilp`/`ilp2` ≤ 1e-6; w8a8 `launch_gemm_i8_f32` vs double; ConvRot involution (regular Hadamard) |
| `test_xmx_emulation.cpp` | host | the two XMX reference emulations (`xmx_reference.hpp`) vs the module kernels: int8 XMX ≈ w8a8 scalar to ~1e-7; bf16 XMX vs gold oracle ≈ 1.1–1.6e-3 per GEMM (the eps_G parity model); int8→bf16 exactness (all 256 values) |
| `test_end_to_end.cpp` | host | synthetic mini-model safetensors → probe → plan/stage → encode S=7/16 in every `TE_GEMM_MODE`; fail-closed fallbacks are bit-exact (xmxbf16→scalar, xmxi8→i8scalar); scalar determinism; w8a8 delta recorded |
| `xmx_inspec_probe.cpp` | **B70 only** (`icpx -fsycl -DTE_ENABLE_XMX_FASTPATH`) | device matrix_combinations print, `__hip_bfloat16`==`sycl::ext::oneapi::bfloat16` bit identity, one IN-SPEC int8 tile GEMM (M=8 and M=7 tail), one bf16 tile GEMM, all verified vs CPU. **Run this FIRST, gated, before any TE fast-path run** (Phase 36 incident discipline) |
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

## What the host tests cannot cover (honest list)

* Compilation and behavior of the joint_matrix kernels (`src/xmx_fastpath.cpp`
  under `-DTE_ENABLE_XMX_FASTPATH`) — `xmx_inspec_probe.cpp` is the compile +
  runtime gate for that; the host tests pin the MATH the kernels must match.
* Hardware fp32-accumulator reassociation inside a tile (bounded ~1e-7, two
  orders below the effects being tested).
* Any performance number.
* `matrix_combinations` member names on the installed 2026.2 headers (the
  matcher compares enum VALUES; if the struct fields differ, that is a
  host-side compile error in `query_caps`, not a device risk).
