#!/usr/bin/env bash
# Phase-57 CPU preflight build: corrected harness with AddressSanitizer (-O0).
set -uo pipefail
R=/tmp/xuan-xpu-p57
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  -o "$R/bin/xpu_p57_fused_small_test_preflight" > "$R/logs/icpx_preflight_build.log" 2>&1
