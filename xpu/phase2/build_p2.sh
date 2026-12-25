#!/usr/bin/env bash
# Build the phase-2 standalone driver on B70.
#   source /opt/intel/oneapi/setvars.sh
#   bash build_p2.sh [build_dir]
# Links against oneAPI dnnl 2026.1 (libdnnl.so.3) + libsycl. No torch needed.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(cd "$HERE/../src" && pwd)"
BUILD="${1:-/tmp/xuan-xpu-p2/build}"
mkdir -p "$BUILD"
DNNL_INC=/opt/intel/oneapi/dnnl/2026.1/include
DNNL_LIB=/opt/intel/oneapi/dnnl/2026.1/lib
icpx -fsycl -O3 -std=c++20 -I "$SRC" \
  "$SRC/p2_bench.cpp" -o "$BUILD/p2_bench" \
  -I "$DNNL_INC" -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" \
  2>&1 | tee "$BUILD/build.log"
echo "built $BUILD/p2_bench"
