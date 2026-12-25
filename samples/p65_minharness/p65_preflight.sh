#!/usr/bin/env bash
# Phase-65 ASan --no-gpu host preflight (no SYCL queue, no device; timeout <= 60 s).
# Runs under AddressSanitizer (-O0 preflight binary) on host-only data:
#   ref_kv_projection + ref_mlp_swiglu on host vectors; pointer audit; no device.
# The harness only accepts --no-gpu for the ASan binary (GPU run must be native).
# Phase 65 adds: the runner-path argument check (--S/--Sp/--dump-rows/--row-offset
# parsing, same argv shape as the GPU run) under --no-gpu so no GPU is touched.
#   RROWS=64 SEQ=128 SP=128 REHEARSE=1 bash ./p65_preflight.sh
set -uo pipefail
R=/tmp/xuan-xpu-p65
cd "$R"
LOG="${LOG:-logs/preflight_nogpu.log}"
export ASAN_OPTIONS="detect_leaks=0:halt_on_error=1:abort_on_error=0:handle_segv=1:handle_abort=1:print_stacktrace=1"
ARGS=(--no-gpu --mlp)
[ -n "${RROWS:-}" ] && ARGS+=(--R "$RROWS")
[ -n "${SEQ:-}" ] && ARGS+=(--S "$SEQ")
[ -n "${SP:-}" ] && ARGS+=(--Sp "$SP")
[ -n "${ROW_OFF:-}" ] && ARGS+=(--row-offset "$ROW_OFF")
[ -n "${REHEARSE:-}" ] && ARGS+=(--rehearse)
[ "${DUMP_ROWS:-}" = "1" ] && ARGS+=(--dump-rows)
z0=$(date +%s.%N)
timeout -k 30 --signal=INT 60 ./bin/xpu_p65_minharness_preflight "${ARGS[@]}" > "$LOG" 2>&1
rc=$?
z1=$(date +%s.%N)
echo "argv: ${ARGS[*]}"
echo "rc=$rc wall_s=$(echo "$z1 - $z0" | bc) log=$LOG"
echo "--- $LOG ---"
cat "$LOG"
