#!/usr/bin/env bash
# Build the phase-4b standalone fast-attention driver on B70 (omni lgrf_sdp bridge).
#   source /opt/intel/oneapi/setvars.sh
#   bash build_p4b.sh [build_dir]
# Needs -ldl (dlopen of the owner venv's omni lgrf_sdp sidecar at runtime).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(cd "$HERE/../src" && pwd)"
BUILD="${1:-/tmp/xuan-xpu-p4b}"
mkdir -p "$BUILD"
icpx -fsycl -O3 -std=c++20 -I "$SRC" "$SRC/p4b_bench.cpp" -o "$BUILD/build_p4b" -ldl 2>&1 | tee "$BUILD/build.log"
echo "built $BUILD/build_p4b"
