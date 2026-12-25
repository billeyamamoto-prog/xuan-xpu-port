#!/usr/bin/env bash
# Phase-61 minimal-harness build — tree /tmp/xuan-xpu-p61 = copy of the p60
# final tree (F1+F7+F8+F9: src/dit_perf_opt.cpp md5 dd7215aa..., F8/F9 GEMM =
# 1 work-group per output element + SLM int64 tree reduce).
#   bin/xpu_p61_minharness_preflight : ASan -O0  -> --no-gpu host preflight ONLY
#   bin/xpu_p61_minharness_native    : -O2 no sanitizer -> the ONLY GPU binary
set -uo pipefail
R=/tmp/xuan-xpu-p61
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
mkdir -p "$R/bin" "$R/logs"
# 1) ASan host preflight (host refs; used with --no-gpu only)
icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  -o "$R/bin/xpu_p61_minharness_preflight" > "$R/logs/minharness_preflight_build.log" 2>&1
echo "preflight build rc=$?"
# 2) native device binary (-O2, NO sanitizer) — the only binary that may touch
#    the GPU.
icpx -fsycl -O2 -g -std=c++20 \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  -o "$R/bin/xpu_p61_minharness_native" > "$R/logs/minharness_native_build.log" 2>&1
echo "native build rc=$?"
echo "errors: $(grep -c "error:" "$R/logs/minharness_preflight_build.log" "$R/logs/minharness_native_build.log" | tr "\n" " ")"
echo "warnings: $(grep -c "warning:" "$R/logs/minharness_preflight_build.log" "$R/logs/minharness_native_build.log" | tr "\n" " ")"
md5sum "$R/bin/xpu_p61_minharness_preflight" "$R/bin/xpu_p61_minharness_native" "$R/src/dit_perf_opt.cpp"
