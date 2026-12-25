#!/usr/bin/env bash
# Build the phase-4 standalone driver on B70 (fast dense attention).
#   source /opt/intel/oneapi/setvars.sh
#   bash build_p4.sh [build_dir]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(cd "$HERE/../src" && pwd)"
BUILD="${1:-/tmp/xuan-xpu-p4/build}"
mkdir -p "$BUILD"
icpx -fsycl -O3 -std=c++20 -I "$SRC" \
  "$SRC/p4_bench.cpp" -o "$BUILD/p4_bench" 2>&1 | tee "$BUILD/build.log"
echo "built $BUILD/p4_bench"
