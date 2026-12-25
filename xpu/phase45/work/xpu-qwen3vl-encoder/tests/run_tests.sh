#!/usr/bin/env bash
# run_tests.sh — host parity tests for xpu-qwen3vl-encoder (phase 37).
#
# Pure host builds: stub SYCL (tests/sycl_stub), serial CPU execution, no GPU.
# These verify the MATH (oracles, XMX emulations, tile decode, fail-closed
# fallbacks, plan/stage/encode plumbing) — NOT device performance or the
# joint_matrix code itself (that is tests/xmx_inspec_probe.cpp on the B70).
set -u
cd "$(dirname "$0")/.."

CXX="${CXX:-g++}"
CXXFLAGS="${CXXFLAGS:--O2 -std=c++20 -Wall -Wextra}"
INC="-I tests/sycl_stub -I include -I src"
OUT="${OUT:-/tmp/te_p37_tests}"
mkdir -p "$OUT"

rc=0
build_and_run() {
    local name="$1"; shift
    echo "== $name =="
    if ! $CXX $CXXFLAGS $INC "$@" -o "$OUT/$name"; then
        echo "BUILD FAILED: $name"; rc=1; return
    fi
    if ! "$OUT/$name"; then
        echo "TEST FAILED: $name"; rc=1
    fi
}

build_and_run test_kernels_oracle  tests/test_kernels_oracle.cpp  src/sycl_kernels.cpp src/qwen3vl_encoder_xpu.cpp src/xmx_fastpath.cpp
build_and_run test_xmx_tiling      tests/test_xmx_tiling.cpp
build_and_run test_xmx_emulation   tests/test_xmx_emulation.cpp  src/sycl_kernels.cpp src/qwen3vl_encoder_xpu.cpp src/xmx_fastpath.cpp
build_and_run test_end_to_end      tests/test_end_to_end.cpp     src/sycl_kernels.cpp src/qwen3vl_encoder_xpu.cpp src/xmx_fastpath.cpp
build_and_run test_xmx_p41_repro   tests/test_xmx_p41_repro.cpp

if [ "$rc" -eq 0 ]; then
    echo "ALL HOST TESTS PASS"
else
    echo "HOST TESTS FAILED"
fi
exit $rc
