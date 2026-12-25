#!/usr/bin/env bash
# Phase-64 ASan --no-gpu host preflight (no SYCL queue, no device; timeout <= 60 s).
# Runs under AddressSanitizer (-O0 preflight binary) on host-only data:
#   ref_kv_projection + ref_mlp_swiglu on host vectors; pointer audit; no device.
# The harness only accepts --no-gpu for the ASan binary (GPU run must be native).
set -uo pipefail
R=/tmp/xuan-xpu-p64
cd "$R"
export ASAN_OPTIONS="detect_leaks=0:halt_on_error=1:abort_on_error=0:handle_segv=1:handle_abort=1:print_stacktrace=1"
z0=$(date +%s.%N)
timeout -k 30 --signal=INT 60 ./bin/xpu_p64_minharness_preflight --no-gpu --mlp ${RROWS:+--R $RROWS} > logs/preflight_nogpu.log 2>&1
rc=$?
z1=$(date +%s.%N)
echo "rc=$rc wall_s=$(echo "$z1 - $z0" | bc)"
echo "--- preflight_nogpu.log ---"
cat logs/preflight_nogpu.log
