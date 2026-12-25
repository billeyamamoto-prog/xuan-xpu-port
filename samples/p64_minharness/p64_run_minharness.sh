#!/usr/bin/env bash
# Phase-63: THE single safe B70 test — native MLP (+KV) R=1 harness
# (`--mlp --R "${RROWS:-1}" --mlp-blocks "${MLP_BLOCKS:-0}" --S "${SEQ:-8}" --dump-rows`) on /tmp/xuan-xpu-p64.
# Rules:
#   * NEVER run the ASan/-O0 binary on the GPU (harness also refuses, rc=6).
#   * External timeout is INT first, KILL only after a 45 s grace — the
#     harness SIGINT handler DRAINS the queue before exiting.
#   * ONE process / ONE queue / ONE handle.  NO retry inside this script.
#   * Phase 64 baseline (same boot as 63, 12:54 +08 reboot):
#     engine_resets=0 / Oops=0 (new boot).  Do NOT use the old 3.
#   * STOP immediately on segfault / timeout / engine reset (0->1) / Oops /
#     SSH hang.  No reboot/poweroff.  Model weights are NOT loaded.
#   * --mlp runs the fused MLP stage as well as the fused KV stage in the
#     same case (the harness runs KV first, then MLP); KV-only is `--R 1`.
set -uo pipefail
R=/tmp/xuan-xpu-p64
TAG="${1:-minharness_mlp_p64}"
RROWS="${3:-1}"
MLP_BLOCKS="${4:-0}"
SEQ="${5:-8}"
TO="${2:-180}"
BIN_NATIVE="$R/bin/xpu_p64_minharness_native"
RUN=$R/runs/$TAG
[ -e "$RUN" ] && { echo "FAIL: run dir exists: $RUN"; exit 2; }
[ -x "$BIN_NATIVE" ] || { echo "FAIL: missing native binary $BIN_NATIVE (build it first)"; exit 2; }
mkdir -p "$RUN"
GATE=$RUN/gate.log
snap() {
  { echo "== $(date -u +%FT%TZ) $1 =="
    echo "engine_resets=$(sudo -n dmesg | grep -c "Engine reset")"
    echo "oops=$(sudo -n dmesg | grep -ciE "Oops|general protection fault")"
    echo "oom=$(sudo -n dmesg | grep -c "Out of memory: Killed process")"
    echo "zombies=$(ps -eo stat= | grep -c "^Z")"
    echo "healthy=$(sudo -n docker ps --format "{{.Status}}" | grep -ci healthy)"
    echo "-- avail_mib=$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)"
    sudo -n xpu-smi stats -d 0 2>&1 | grep -E "GPU Memory Used|GPU Utilization" | head -2
    echo "-- xpu-smi ps nodata=$(xpu-smi ps 2>&1 | grep -c "No data")"
  }
}
snap before > "$GATE" 2>&1
RES0=$(sudo -n dmesg | grep -c "Engine reset")
# 0.5 s sampling; read-only xpu-smi, does not touch the GPU workload.
( while true; do echo "RAW,$(date +%s.%N)"; sudo -n xpu-smi stats -d 0 2>&1 || true; echo "RAWEND"; sleep 0.5; done ) >>"$RUN/mon.log" 2>&1 &
MON_PID=$!
( while true; do echo "$(date +%s.%N),avail_mib,$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)"; sleep 0.5; done ) >>"$RUN/host_mem.log" 2>&1 &
MEM_PID=$!
cleanup() { set +e; kill "$MON_PID" "$MEM_PID" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT
{
  echo "=== p63 minimal-harness run $(date -Iseconds) ==="
  echo "bin=$BIN_NATIVE md5=$(md5sum $BIN_NATIVE)"
  echo "src md5=$(md5sum $R/src/xpu_p57_fused_small_test.cpp)"
  echo "module md5=$(md5sum $R/src/dit_perf_opt.cpp)"
  echo "hpp md5=$(md5sum $R/include/xpu_dit_perf_opt/dit_perf_opt.hpp)"
  echo "ASAN_OPTIONS=${ASAN_OPTIONS:-<unset>}"
  "$(command -v g++)" --version | head -1
  set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
  icpx --version 2>/dev/null | head -2
} > "$RUN/env_snapshot.txt" 2>&1
export SYCL_PI_LEVEL0_TRACING=0
# INT at $TO, KILL only +45 s later (grace for the drain path; must never fire).
z0=$(date +%s.%N)
timeout -k 45 --signal=INT "$TO" "$BIN_NATIVE" --mlp --R "${RROWS:-1}" --mlp-blocks "${MLP_BLOCKS:-0}" --S "${SEQ:-8}" --dump-rows > "$RUN/harness.log" 2>&1
rc=$?
z1=$(date +%s.%N)
echo "rc=$rc" > "$RUN/rc.txt"
echo "wall_s=$(echo "$z1 - $z0" | bc)" > "$RUN/wall.txt"
snap after >> "$GATE" 2>&1
RES1=$(sudo -n dmesg | grep -c "Engine reset")
echo "RESET_BEFORE=$RES0 RESET_AFTER=$RES1" >> "$GATE"
echo "---- p63 minharness result ----"
echo "rc=$rc wall=$(cat "$RUN/wall.txt") (expected <= 60 s)"
echo "resets: before=$RES0 after=$RES1 (MUST be equal)"
echo "harness.log stage lines:"; grep -E "\[STAGE\]|\[ABORT\]|RESULT|relL2|FATAL|REFUSING|ok=|SUMMARY|pointer audit" "$RUN/harness.log" || true
[ "$RES0" = "$RES1" ] || echo "*** ENGINE RESET DETECTED — STOP, do not retry, report ***"
[ "$rc" = "0" ] || echo "*** rc=$rc — STOP, do not retry, report ***"
