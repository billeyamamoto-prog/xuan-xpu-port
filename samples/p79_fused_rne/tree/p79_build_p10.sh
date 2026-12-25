#!/usr/bin/env bash
# Phase-79: build libp10dit.so on /tmp/xuan-xpu-p79 (copy of p78 tree) with the
# Phase-79 RNE reconcile: bf16_round is now round-to-nearest-even (matches the
# SYCL (bf16)(float) cast of the validated dense phase-13d path), the dense
# rope output arithmetic is a single shared helper p10_dense_rope_out_f32 used
# by both the device kernels and the host ref, and the P10_FUSED_KV_DIAG
# diagnostic is compiled in (default OFF).  Everything else identical to p78.
set -uo pipefail
R=/tmp/xuan-xpu-p79
cd "$R"
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
DNNL_INC=/opt/intel/oneapi/dnnl/2026.1/include
DNNL_LIB=/opt/intel/oneapi/dnnl/2026.1/lib
mkdir -p build logs src
cp -a src_p79/dit_perf_opt_p79.cpp src/dit_perf_opt.cpp
cp -a src_p79/dit_perf_opt_p79.hpp src/dit_perf_opt.hpp
cp -a src_p79/p10_long_dit_p79.cpp src/p10_long_dit.cpp
md5sum src/p10_long_dit.cpp src/dit_perf_opt.cpp src/dit_perf_opt.hpp src/p11_attn_micro.cpp src/p11_attn_micro.hpp src/xpu_i8_gemm.cpp
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src \
  src/p10_long_dit.cpp src/dit_perf_opt.cpp src/p11_attn_micro.cpp \
  -o build/libp10dit.so \
  -I "$DNNL_INC" -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" -ldl > logs/build_p10_p79.log 2>&1
rc=$?
echo "libp10dit build rc=$rc"
echo "errors p10=$(grep -c "error:" logs/build_p10_p79.log) warnings p10=$(grep -c "warning:" logs/build_p10_p79.log)"
md5sum build/libp10dit.so 2>/dev/null
if [ "$rc" = "0" ]; then
  echo "xpu_i8_gemm symbols: $(nm -D build/libp10dit.so | grep -c "xpu_i8_gemm_bf16\|xpu_i8_gemm_f32")"
  echo "p10 api symbols: $(nm -D build/libp10dit.so | grep -c "p10_forward\|p10_reset\|p10_attn_bench")"
  echo "dnnl deps: $(ldd build/libp10dit.so | grep -ci dnnl)"
fi
exit $rc
