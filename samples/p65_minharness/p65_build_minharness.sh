#!/usr/bin/env bash
# Phase-65 minimal-harness build — tree /tmp/xuan-xpu-p65 = copy of
# /tmp/xuan-xpu-p64 (validated Phase-64 row-tiling tree: dit_perf_opt.cpp
# e7099f87…, harness a2b90fbc…, hpp 742bd96e…) — NO source change in p65
# (kernel/wrapper/harness code is byte-identical to p64; only the runner
# scripts are fixed: --Sp forwarded, monitor/gate extended).
#   bin/xpu_p65_minharness_preflight : ASan -O0  -> --no-gpu host preflight ONLY
#   bin/xpu_p65_minharness_native    : -O2 no sanitizer -> the ONLY GPU binary
set -uo pipefail
R=/tmp/xuan-xpu-p65
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
mkdir -p "$R/bin" "$R/logs"
icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  -o "$R/bin/xpu_p65_minharness_preflight" > "$R/logs/minharness_preflight_build.log" 2>&1
echo "preflight build rc=$?"
icpx -fsycl -O2 -g -std=c++20 \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  -o "$R/bin/xpu_p65_minharness_native" > "$R/logs/minharness_native_build.log" 2>&1
echo "native build rc=$?"
echo "errors: $(grep -c "error:" "$R/logs/minharness_preflight_build.log" "$R/logs/minharness_native_build.log" | tr "\n" " ")"
echo "warnings: $(grep -c "warning:" "$R/logs/minharness_preflight_build.log" "$R/logs/minharness_native_build.log" | tr "\n" " ")"
md5sum "$R/bin/xpu_p65_minharness_preflight" "$R/bin/xpu_p65_minharness_native" "$R/src/dit_perf_opt.cpp" "$R/src/xpu_p57_fused_small_test.cpp" "$R/include/xpu_dit_perf_opt/dit_perf_opt.hpp"
echo "preflight asan syms: $(nm "$R/bin/xpu_p65_minharness_preflight" 2>/dev/null | grep -ci __asan)  native asan syms: $(nm "$R/bin/xpu_p65_minharness_native" 2>/dev/null | grep -ci __asan)  native DeviceSanitizer strings: $(strings "$R/bin/xpu_p65_minharness_native" | grep -ci DeviceSanitizer)"
