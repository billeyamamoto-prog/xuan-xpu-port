#!/usr/bin/env bash
# Phase-76: build libp10dit.so with the OPTIONAL fused KV/MLP integration
# (p10_long_dit.cpp + dit_perf_opt.cpp + p11_attn_micro.cpp + xpu_i8_gemm.cpp).
# Tree: /tmp/xuan-xpu-p76 (copy of p75 tree; p75/p74 trees untouched).
#   usage: bash ./p76_build_p10.sh
# Sources: src_p76/{p10_long_dit.cpp,dit_perf_opt.cpp,dit_perf_opt.hpp} (new)
#          src/{xpu_i8_gemm.cpp,p11_attn_micro.cpp,p11_attn_micro.hpp,...} (p75
#          validated, unchanged); p6_dit.cpp includes nothing new.
# Note: dit_perf_opt.cpp needs -I src_p76; its detail_kernels are anonymous
# namespace (internal linkage in this TU only; declared extern "C" gemm symbols
# resolve to src/xpu_i8_gemm.cpp).
set -uo pipefail
R=/tmp/xuan-xpu-p76
cd "$R"
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
DNNL_INC=/opt/intel/oneapi/dnnl/2026.1/include
DNNL_LIB=/opt/intel/oneapi/dnnl/2026.1/lib
mkdir -p build logs src
cp -a src_p76/dit_perf_opt.cpp src/dit_perf_opt.cpp
cp -a src_p76/dit_perf_opt.hpp src/dit_perf_opt.hpp
cp -a src_p76/p10_long_dit.cpp src/p10_long_dit.cpp
md5sum src/p10_long_dit.cpp src/dit_perf_opt.cpp src/dit_perf_opt.hpp src/p11_attn_micro.cpp src/p11_attn_micro.hpp src/xpu_i8_gemm.cpp
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src \
  src/p10_long_dit.cpp src/dit_perf_opt.cpp src/p11_attn_micro.cpp \
  -o build/libp10dit.so \
  -I "$DNNL_INC" -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" -ldl > logs/build_p10_p76.log 2>&1
rc=$?
echo "libp10dit build rc=$rc"
echo "errors p10=$(grep -c 'error:' logs/build_p10_p76.log) warnings p10=$(grep -c 'warning:' logs/build_p10_p76.log)"
md5sum build/libp10dit.so 2>/dev/null
if [ "$rc" = "0" ]; then
  echo "xpu_i8_gemm symbols: $(nm -D build/libp10dit.so | grep -c 'xpu_i8_gemm_bf16\|xpu_i8_gemm_f32')"
  echo "p10 api symbols: $(nm -D build/libp10dit.so | grep -c 'p10_forward\|p10_reset\|p10_attn_bench')"
  echo "dnnl deps: $(ldd build/libp10dit.so | grep -ci dnnl)"
fi
exit $rc
