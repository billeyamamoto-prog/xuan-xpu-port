#!/usr/bin/env bash
# Phase-64 minimal-harness build — tree /tmp/xuan-xpu-p64 = copy of /tmp/xuan-xpu-p63 13:26 + row-tiling wrappers + harness flags
# (validated Phase-62 KV tree, md5 977e243c… / 742bd96e… / b2b8b51e…) + the
# Phase-63 MLP static fixes (PHASE63-M1 SLM-inclusive WI cap + wfc1/wfc2 layout
# guard, M2 explicit event chaining in launch_fused_mlp_swiglu, M3 WG-parallel
# rowwise max via wg_max_reduce, M4 drop the dead d_fc1 scratch).
#   bin/xpu_p64_minharness_preflight : ASan -O0  -> --no-gpu host preflight ONLY
#   bin/xpu_p64_minharness_native    : -O2 no sanitizer -> the ONLY GPU binary
set -uo pipefail
R=/tmp/xuan-xpu-p64
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
mkdir -p "$R/bin" "$R/logs"
icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  -o "$R/bin/xpu_p64_minharness_preflight" > "$R/logs/minharness_preflight_build.log" 2>&1
echo "preflight build rc=$?"
icpx -fsycl -O2 -g -std=c++20 \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  -o "$R/bin/xpu_p64_minharness_native" > "$R/logs/minharness_native_build.log" 2>&1
echo "native build rc=$?"
echo "errors: $(grep -c "error:" "$R/logs/minharness_preflight_build.log" "$R/logs/minharness_native_build.log" | tr "\n" " ")"
echo "warnings: $(grep -c "warning:" "$R/logs/minharness_preflight_build.log" "$R/logs/minharness_native_build.log" | tr "\n" " ")"
md5sum "$R/bin/xpu_p64_minharness_preflight" "$R/bin/xpu_p64_minharness_native" "$R/src/dit_perf_opt.cpp" "$R/src/xpu_p57_fused_small_test.cpp" "$R/include/xpu_dit_perf_opt/dit_perf_opt.hpp"
