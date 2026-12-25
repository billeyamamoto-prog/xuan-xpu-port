#!/usr/bin/env bash
# Phase-68 ASan --no-gpu host preflight (no SYCL queue, no device; timeout <= 60 s).
# Same as p65 preflight, but the tree is /tmp/xuan-xpu-p68b and the binary is
# the oneDNN/XMX-linked p66 preflight (ASan -O0).  --no-gpu runs ref_* on
# host-only arrays; no device pointer, no xpu_i8_gemm_bf16 call.
#   RROWS=1 SEQ=128 SP=128 bash ./p66_preflight.sh
#   RROWS=64 SEQ=128 SP=128 REHEARSE=1 DUMP_ROWS=1 bash ./p66_preflight.sh
set -uo pipefail
R=/tmp/xuan-xpu-p68b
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
timeout -k 30 --signal=INT 60 ./bin/xpu_p68b_minharness_preflight "${ARGS[@]}" > "$LOG" 2>&1
rc=$?
z1=$(date +%s.%N)
echo "argv: ${ARGS[*]}"
echo "rc=$rc wall_s=$(echo "$z1 - $z0" | bc) log=$LOG"
echo "--- $LOG ---"
cat "$LOG"
