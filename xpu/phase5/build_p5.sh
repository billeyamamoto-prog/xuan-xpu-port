#!/usr/bin/env bash
# Build the phase-5 standalone driver on B70 (50-layer DiT forward + final layer).
#   source /opt/intel/oneapi/setvars.sh
#   bash build_p5.sh [build_dir]
# Links oneAPI dnnl 2026.1 (libdnnl.so.3) + libsycl + libdl (omni sidecar dlopen).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(cd "$HERE/../src" && pwd)"
BUILD="${1:-/tmp/xuan-xpu-p5/build}"
mkdir -p "$BUILD"
DNNL_INC=/opt/intel/oneapi/dnnl/2026.1/include
DNNL_LIB=/opt/intel/oneapi/dnnl/2026.1/lib
icpx -fsycl -O3 -std=c++20 -I "$SRC" \
  "$SRC/p5_dit_run.cpp" -o "$BUILD/p5_dit_run" \
  -I "$DNNL_INC" -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" -ldl \
  2>&1 | tee "$BUILD/build.log"
echo "built $BUILD/p5_dit_run"
