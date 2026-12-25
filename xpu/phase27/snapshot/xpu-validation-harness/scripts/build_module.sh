#!/usr/bin/env bash
# build_module.sh — per-module build wrapper for the xuan-XPU harness.
# Builds one module with host C++20 (g++/clang++) or SYCL (icpx -fsycl).
#
# Usage:
#   build_module.sh <module_dir> [host|sycl] [timeout_s]
#
# Original code, Apache-2.0. Public information only.
set -euo pipefail

MOD_DIR="${1:?usage: build_module.sh <module_dir> [host|sycl] [timeout_s]}"
KIND="${2:-host}"
TIMEOUT="${3:-300}"

if [[ ! -d "$MOD_DIR" ]]; then
    echo "ERROR: module dir not found: $MOD_DIR" >&2
    exit 1
fi

if [[ "$KIND" == "host" ]]; then
    CXX="${CXX:-g++}"
    if ! command -v "$CXX" >/dev/null 2>&1; then
        echo "SKIP: no host C++ compiler ($CXX)" >&2
        exit 0
    fi
    if [[ -f "$MOD_DIR/CMakeLists.txt" ]]; then
        BUILD_DIR="$MOD_DIR/build_host"
        cmake -S "$MOD_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
        cmake --build "$BUILD_DIR" -j"$(nproc)"
    else
        echo "INFO: no CMakeLists.txt in $MOD_DIR; see BUILD.md for manual build" >&2
        exit 0
    fi
elif [[ "$KIND" == "sycl" ]]; then
    CXX="${SYCL_CXX:-icpx}"
    if ! command -v "$CXX" >/dev/null 2>&1; then
        echo "SKIP: no SYCL compiler ($CXX)" >&2
        exit 0
    fi
    if [[ -f "$MOD_DIR/CMakeLists.txt" ]]; then
        BUILD_DIR="$MOD_DIR/build_sycl"
        cmake -S "$MOD_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DXPU_BUILD_SYCL=ON
        cmake --build "$BUILD_DIR" -j"$(nproc)"
    else
        echo "INFO: no CMakeLists.txt in $MOD_DIR; see BUILD.md for manual SYCL build" >&2
        exit 0
    fi
else
    echo "ERROR: unknown build kind $KIND (host|sycl)" >&2
    exit 1
fi

echo "BUILD OK: $MOD_DIR ($KIND)"
