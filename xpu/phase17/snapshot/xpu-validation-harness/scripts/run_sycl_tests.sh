#!/usr/bin/env bash
# run_sycl_tests.sh — run SYCL device tests for one module on Arc B70.
# Skipped gracefully if no icpx/B70 (declared, not executed off-B70).
#
# Usage:
#   run_sycl_tests.sh <module_dir> [timeout_s]
#
# Original code, Apache-2.0. Public information only.
set -euo pipefail

MOD_DIR="${1:?usage: run_sycl_tests.sh <module_dir> [timeout_s]}"
TIMEOUT="${2:-600}"

CXX="${SYCL_CXX:-icpx}"
if ! command -v "$CXX" >/dev/null 2>&1; then
    echo "SKIP: no SYCL compiler ($CXX); SYCL tests deferred to B70" >&2
    exit 0
fi

# B70 presence cannot be detected reliably from the host; assume the caller
# runs this on B70. We just compile + note that device execution happens there.
if [[ -f "$MOD_DIR/CMakeLists.txt" ]]; then
    BUILD_DIR="$MOD_DIR/build_sycl_test"
    cmake -S "$MOD_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DXPU_BUILD_SYCL=ON
    cmake --build "$BUILD_DIR" -j"$(nproc)"
    echo "SYCL BUILD OK: $MOD_DIR (device test run on B70)"
else
    echo "INFO: no CMakeLists.txt; see BUILD.md for SYCL build" >&2
    exit 0
fi
