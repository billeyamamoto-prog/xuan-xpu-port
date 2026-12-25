#!/usr/bin/env bash
# Phase-62 minimal-harness build — tree /tmp/xuan-xpu-p62 (rebuilt after the
# 12:54 (+08) owner reboot wiped /tmp): p61 source (dd7215aa… / 742bd96e… /
# c96ff46a…) + Phase-62 fixes (PHASE62-F1 GEMM chunked WG-per-output geometry,
# F2 divergent-barrier guard, F3 explicit event chaining; harness in-order
# queue + --dump-stages).
#   bin/xpu_p62_minharness_preflight : ASan -O0  -> --no-gpu host preflight ONLY
#   bin/xpu_p62_minharness_native    : -O2 no sanitizer -> the ONLY GPU binary
set -uo pipefail
R=/tmp/xuan-xpu-p62
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
mkdir -p "$R/bin" "$R/logs"
icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  -o "$R/bin/xpu_p62_minharness_preflight" > "$R/logs/minharness_preflight_build.log" 2>&1
echo "preflight build rc=$?"
icpx -fsycl -O2 -g -std=c++20 \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  -o "$R/bin/xpu_p62_minharness_native" > "$R/logs/minharness_native_build.log" 2>&1
echo "native build rc=$?"
echo "errors: $(grep -c "error:" "$R/logs/minharness_preflight_build.log" "$R/logs/minharness_native_build.log" | tr "\n" " ")"
echo "warnings: $(grep -c "warning:" "$R/logs/minharness_preflight_build.log" "$R/logs/minharness_native_build.log" | tr "\n" " ")"
md5sum "$R/bin/xpu_p62_minharness_preflight" "$R/bin/xpu_p62_minharness_native" "$R/src/dit_perf_opt.cpp"
