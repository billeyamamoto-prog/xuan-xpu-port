#!/usr/bin/env bash
# Phase-74: rebuild the p10 tree on B70 (/tmp/xuan-xpu-p74) from the worktree
# sources + the NIMNIM p11_attn_micro_p10.patch (adapted: no flash backend in
# this tree).  p10_build.py copies site/src + site/phase6/p6_dit.cpp +
# site/phase10/{p10_long_dit.cpp,p11_attn_micro.cpp,p11_attn_micro.hpp}.
set -uo pipefail
R=/tmp/xuan-xpu-p81
cd "$R"
cp -a site/src/*.cpp site/src/*.hpp src/ 2>/dev/null || true
cp -a site/phase10/p10_long_dit.cpp src/p10_long_dit.cpp
cp -a site/phase10/p11_attn_micro.cpp src/p11_attn_micro.cpp
cp -a site/phase10/p11_attn_micro.hpp src/p11_attn_micro.hpp
cp -a site/phase6/p6_dit.cpp src/p6_dit.cpp
md5sum src/p10_long_dit.cpp src/p11_attn_micro.cpp src/p11_attn_micro.hpp src/p6_dit.cpp src/p5_dit_run.cpp src/xpu_i8_gemm.cpp
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
DNNL_INC=/opt/intel/oneapi/dnnl/2026.1/include
DNNL_LIB=/opt/intel/oneapi/dnnl/2026.1/lib
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp src/p11_attn_micro.cpp \
  -o build/libp10dit.so \
  -I "$DNNL_INC" -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" -ldl > logs/p81_build_p10.log 2>&1
echo "libp10dit build rc=$?"
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p6_dit.cpp -o build/libp6dit.so \
  -I "$DNNL_INC" -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" -ldl > logs/p81_build_p6.log 2>&1
echo "libp6dit build rc=$?"
echo "errors p10=$(grep -c 'error:' logs/p81_build_p10.log) p6=$(grep -c 'error:' logs/p81_build_p6.log)"
echo "warnings p10=$(grep -c 'warning:' logs/p81_build_p10.log) p6=$(grep -c 'warning:' logs/p81_build_p6.log)"
md5sum build/libp10dit.so build/libp6dit.so 2>/dev/null
nm -D build/libp10dit.so 2>/dev/null | grep -c "p10_forward\|p10_reset\|p10_attn_bench" || true
