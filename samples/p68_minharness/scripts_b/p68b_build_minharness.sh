#!/usr/bin/env bash
# Phase-68 minimal-harness build — tree /tmp/xuan-xpu-p68b (copy of p65 tree +
# merged bot-2 XMX/oneDNN GEMM redesign: wrappers call xpu_i8_gemm_bf16/f32 from
# xpu/src/xpu_i8_gemm.cpp, linked here with oneDNN 2026.1; P66_PROFILE stage
# timing is opt-in via P66_PROFILE=1). PHASE67: fc1 GEMM uses xpu_i8_gemm_f32
# (f32 output) with the f32-input epilogue; V host-reference index fixed.
#   bin/xpu_p68b_minharness_preflight : ASan -O0  -> --no-gpu host preflight ONLY
#   bin/xpu_p68b_minharness_native    : -O2 no sanitizer -> the ONLY GPU binary
set -uo pipefail
# PHASE68: build flags identical to p67; profile env switches are read at runtime.
R=/tmp/xuan-xpu-p68b
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
DNNL_INC=/opt/intel/oneapi/dnnl/2026.1/include
DNNL_LIB=/opt/intel/oneapi/dnnl/2026.1/lib
mkdir -p "$R/bin" "$R/logs"
icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  "$R/src/xpu_i8_gemm/xpu_i8_gemm.cpp" \
  -I "$DNNL_INC" -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" \
  -o "$R/bin/xpu_p68b_minharness_preflight" > "$R/logs/minharness_preflight_build.log" 2>&1
echo "preflight build rc=$?"
icpx -fsycl -O2 -g -std=c++20 \
  -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" \
  "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" \
  "$R/src/xpu_i8_gemm/xpu_i8_gemm.cpp" \
  -I "$DNNL_INC" -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" \
  -o "$R/bin/xpu_p68b_minharness_native" > "$R/logs/minharness_native_build.log" 2>&1
echo "native build rc=$?"
echo "errors: $(grep -c "error:" "$R/logs/minharness_preflight_build.log" "$R/logs/minharness_native_build.log" | tr "\n" " ")"
echo "warnings: $(grep -c "warning:" "$R/logs/minharness_preflight_build.log" "$R/logs/minharness_native_build.log" | tr "\n" " ")"
md5sum "$R/bin/xpu_p68b_minharness_preflight" "$R/bin/xpu_p68b_minharness_native" "$R/src/dit_perf_opt.cpp" "$R/src/xpu_p57_fused_small_test.cpp" "$R/include/xpu_dit_perf_opt/dit_perf_opt.hpp" "$R/src/xpu_i8_gemm/xpu_i8_gemm.cpp"
echo "preflight asan syms: $(nm "$R/bin/xpu_p68b_minharness_preflight" 2>/dev/null | grep -ci __asan)  native asan syms: $(nm "$R/bin/xpu_p68b_minharness_native" 2>/dev/null | grep -ci __asan)  native DeviceSanitizer strings: $(strings "$R/bin/xpu_p68b_minharness_native" | grep -ci DeviceSanitizer)"
echo "xpu_i8_gemm_bf16 symbols:"; nm -C "$R/bin/xpu_p68b_minharness_native" 2>/dev/null | grep -i "xpu_i8_gemm_bf16" | head -5
echo "xpu_i8_gemm_f32  symbols:"; nm -C "$R/bin/xpu_p68b_minharness_native" 2>/dev/null | grep -i "xpu_i8_gemm_f32" | head -5
echo "xpu_i8_gemm_f32 is referenced as UNDEF-or-T (oneDNN link):"; nm "$R/bin/xpu_p68b_minharness_native" | grep -c "xpu_i8_gemm_f32"
echo "xpu_i8_gemm_f32 shared-lib deps:"; ldd "$R/bin/xpu_p68b_minharness_native" | grep -ci dnnl
