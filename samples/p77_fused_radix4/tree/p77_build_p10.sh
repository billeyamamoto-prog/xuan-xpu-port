#!/usr/bin/env bash
# Phase-77: build libp10dit.so on /tmp/xuan-xpu-p77 (copy of p76 tree) with the
# reconciled radix-4 ConvRot fused KV/MLP module (src_p77/dit_perf_opt.cpp).
# Everything else identical to p76_build_p10.sh (p76/p75 trees untouched).
set -uo pipefail
R=/tmp/xuan-xpu-p77
cd "$R"
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
DNNL_INC=/opt/intel/oneapi/dnnl/2026.1/include
DNNL_LIB=/opt/intel/oneapi/dnnl/2026.1/lib
mkdir -p build logs src
cp -a src_p77/dit_perf_opt.cpp src/dit_perf_opt.cpp
cp -a src/dit_perf_opt.hpp src/dit_perf_opt.hpp
cp -a src_p76/p10_long_dit.cpp src/p10_long_dit.cpp
md5sum src/p10_long_dit.cpp src/dit_perf_opt.cpp src/dit_perf_opt.hpp src/p11_attn_micro.cpp src/p11_attn_micro.hpp src/xpu_i8_gemm.cpp
if [ -f build/libp10dit.so ]; then cp -a build/libp10dit.so build/libp10dit_p76.so.bak; fi
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src \
  src/p10_long_dit.cpp src/dit_perf_opt.cpp src/p11_attn_micro.cpp \
  -o build/libp10dit.so \
  -I "$DNNL_INC" -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" -ldl > logs/build_p10_p77.log 2>&1
rc=$?
echo "libp10dit build rc=$rc"
echo "errors p10=$(grep -c "error:" logs/build_p10_p77.log) warnings p10=$(grep -c "warning:" logs/build_p10_p77.log)"
md5sum build/libp10dit.so 2>/dev/null
if [ "$rc" = "0" ]; then
  echo "xpu_i8_gemm symbols: $(nm -D build/libp10dit.so | grep -c "xpu_i8_gemm_bf16\|xpu_i8_gemm_f32")"
  echo "p10 api symbols: $(nm -D build/libp10dit.so | grep -c "p10_forward\|p10_reset\|p10_attn_bench")"
  echo "dnnl deps: $(ldd build/libp10dit.so | grep -ci dnnl)"
fi
exit $rc
