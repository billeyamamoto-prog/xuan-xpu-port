#!/usr/bin/env bash
# Phase-58 minimal-harness build: TWO binaries, two purposes (never mix them).
#   bin/xpu_p58_minharness_preflight : ASan -O0  -> --no-gpu host preflight ONLY
#   bin/xpu_p58_minharness_native    : -O2 no sanitizer -> the ONLY GPU binary
# The harness itself refuses the device path under ASan (rc=6), but the build
# split is the primary guard.  Sources: p58 tree (p57 corrected harness +
# NIMNIM minharness patch, KV-only default; dit_perf_opt.cpp already carries
# the round-3 C1/C4/C5 fixes, md5 601616a1 -> identical to bot-2 current bodies).
set -uo pipefail
R=/tmp/xuan-xpu-p58
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
mkdir -p "$R/bin" "$R/logs"
# 1) ASan host preflight (host refs; used with --no-gpu only)
icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  -o "$R/bin/xpu_p58_minharness_preflight" > "$R/logs/minharness_preflight_build.log" 2>&1
echo "preflight build rc=$?"
# 2) native device binary (-O2, NO sanitizer) — the only binary that may touch
#    the GPU.  Same sources; sanitizer instrumentation of kernel global
#    accesses was the dominant slowdown in the 240 s run.
icpx -fsycl -O2 -g -std=c++20 \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  -o "$R/bin/xpu_p58_minharness_native" > "$R/logs/minharness_native_build.log" 2>&1
echo "native build rc=$?"
echo "errors: $(grep -c "error:" "$R/logs/minharness_preflight_build.log" "$R/logs/minharness_native_build.log" | tr "\n" " ")"
