#!/usr/bin/env bash
# Phase-60 minimal-harness build (p60 tree = p59 tree + Phase-60 parallel kernel
# bodies adapted from the bot-2 PHASE58 prototype; validated wrappers + p59
# audit fix + validated dense path unchanged).
#   bin/xpu_p60_minharness_preflight : ASan -O0  -> --no-gpu host preflight ONLY
#   bin/xpu_p60_minharness_native    : -O2 no sanitizer -> the ONLY GPU binary
set -uo pipefail
R=/tmp/xuan-xpu-p60
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
mkdir -p "$R/bin" "$R/logs"
# 1) ASan host preflight (host refs; used with --no-gpu only)
icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  -o "$R/bin/xpu_p60_minharness_preflight" > "$R/logs/minharness_preflight_build.log" 2>&1
echo "preflight build rc=$?"
# 2) native device binary (-O2, NO sanitizer) — the only binary that may touch
#    the GPU.
icpx -fsycl -O2 -g -std=c++20 \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  -o "$R/bin/xpu_p60_minharness_native" > "$R/logs/minharness_native_build.log" 2>&1
echo "native build rc=$?"
echo "errors: $(grep -c "error:" "$R/logs/minharness_preflight_build.log" "$R/logs/minharness_native_build.log" | tr "\n" " ")"
echo "warnings: $(grep -c "warning:" "$R/logs/minharness_preflight_build.log" "$R/logs/minharness_native_build.log" | tr "\n" " ")"
