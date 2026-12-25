#!/usr/bin/env bash
# Phase-10 build on B70: libp10dit.so (chunked long-seq DiT) + libp6dit.so (dense reference).
# Needs: the site dir with src/ (xpu/src + p6_dit.cpp + p10_long_dit.cpp), see p10_build.py.
#   source /opt/intel/oneapi/setvars.sh
#   bash build_p10.sh [/tmp/xuan-xpu-p10]
set -eo pipefail
OUT="${1:-/tmp/xuan-xpu-p10}"
cd "$OUT"
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
DNNL_INC=/opt/intel/oneapi/dnnl/2026.1/include
DNNL_LIB=/opt/intel/oneapi/dnnl/2026.1/lib
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp -o build/libp10dit.so \
  -I "$DNNL_INC" -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" -ldl > build/build.log 2>&1
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p6_dit.cpp -o build/libp6dit.so \
  -I "$DNNL_INC" -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" -ldl > build/build_p6.log 2>&1
echo "built $OUT/build/libp10dit.so + libp6dit.so"
