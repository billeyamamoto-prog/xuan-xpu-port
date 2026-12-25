#!/usr/bin/env bash
set -eo pipefail
OUT="${1:-/tmp/xuan-xpu-p56}"
cd "$OUT"
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
DNNL_INC=/opt/intel/oneapi/dnnl/2026.1/include
DNNL_LIB=/opt/intel/oneapi/dnnl/2026.1/lib
mkdir -p build
icpx -fsycl -O3 -std=c++20 -fPIC -shared -fno-strict-aliasing -I src -I include -I include/xpu_dit_perf_opt -I "$DNNL_INC" src/p10_long_dit.cpp src/p11_attn_flash.cpp src/dit_perf_opt.cpp \
  -o build/libp10dit.so \
  -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" -ldl > build/build.log 2>&1
echo "built $OUT/build/libp10dit.so"
