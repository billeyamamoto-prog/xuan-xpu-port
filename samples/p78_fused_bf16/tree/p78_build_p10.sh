#!/usr/bin/env bash
# Phase-78: build libp10dit.so on /tmp/xuan-xpu-p78 (copy of p77 tree) with the
# Phase-78 reconciled fused KV/MLP module: radix-4 ConvRot inner m loop at all
# 8 scalar sites (host + 7 device lane-0), bf16_round RoPE/V intermediate
# rounding (serial + parallel), and the p10 Option A toggle
# (P10_FUSED_FC1_F32, default 0 => fused MLP fc1 bf16 output, matching dense).
# Everything else identical to p77_build_p10.sh (p77/p76/p75 trees untouched).
set -uo pipefail
R=/tmp/xuan-xpu-p78
cd "$R"
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
DNNL_INC=/opt/intel/oneapi/dnnl/2026.1/include
DNNL_LIB=/opt/intel/oneapi/dnnl/2026.1/lib
mkdir -p build logs src
cp -a src_p78/dit_perf_opt_p78.cpp src/dit_perf_opt.cpp
cp -a src/dit_perf_opt.hpp src/dit_perf_opt.hpp
cp -a src_p78/p10_long_dit_p78.cpp src/p10_long_dit.cpp
md5sum src/p10_long_dit.cpp src/dit_perf_opt.cpp src/dit_perf_opt.hpp src/p11_attn_micro.cpp src/p11_attn_micro.hpp src/xpu_i8_gemm.cpp
if [ -f build/libp10dit.so ]; then cp -a build/libp10dit_p77.so.bak build/libp10dit_p77.so.bak 2>/dev/null; cp -a build/libp10dit.so build/libp10dit_p77.so.bak; fi
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src \
  src/p10_long_dit.cpp src/dit_perf_opt.cpp src/p11_attn_micro.cpp \
  -o build/libp10dit.so \
  -I "$DNNL_INC" -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" -ldl > logs/build_p10_p78.log 2>&1
rc=$?
echo "libp10dit build rc=$rc"
echo "errors p10=$(grep -c "error:" logs/build_p10_p78.log) warnings p10=$(grep -c "warning:" logs/build_p10_p78.log)"
md5sum build/libp10dit.so 2>/dev/null
if [ "$rc" = "0" ]; then
  echo "xpu_i8_gemm symbols: $(nm -D build/libp10dit.so | grep -c "xpu_i8_gemm_bf16\|xpu_i8_gemm_f32")"
  echo "p10 api symbols: $(nm -D build/libp10dit.so | grep -c "p10_forward\|p10_reset\|p10_attn_bench")"
  echo "dnnl deps: $(ldd build/libp10dit.so | grep -ci dnnl)"
fi
exit $rc
