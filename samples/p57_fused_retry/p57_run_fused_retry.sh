#!/usr/bin/env bash
# Phase-57: ONE gated corrected-harness run on B70 (ASan preflight binary).
# Safety: single process / single queue; timeout --signal=KILL; VRAM snapshot;
# before/after health gate; stop immediately on segfault/timeout/reset(2->3)/
# Oops/SSH hang.  No retry inside this script.  Model weights are NOT loaded
# (synthetic data only; weights are ~1 GiB total on device).  Read-only.
set -uo pipefail
R=/tmp/xuan-xpu-p57
TAG="${1:-fused_retry}"
TO="${2:-240}"
RUN=$R/runs/$TAG
BIN=$R/bin/xpu_p57_fused_small_test_preflight
[ -e "$RUN" ] && { echo "FAIL: run dir exists: $RUN"; exit 2; }
[ -x "$BIN" ] || { echo "FAIL: missing $BIN"; exit 2; }
mkdir -p "$RUN"
GATE=$RUN/gate.log
snap() {
  { echo "== $(date -u +%FT%TZ) $1 =="
    echo "engine_resets=$(sudo -n dmesg | grep -c 'Engine reset')"
    echo "oops=$(sudo -n dmesg | grep -ciE 'Oops|general protection fault')"
    echo "oom=$(sudo -n dmesg | grep -c 'Out of memory: Killed process')"
    echo "zombies=$(ps -eo stat= | grep -c '^Z')"
    echo "healthy=$(sudo -n docker ps --format '{{.Status}}' | grep -ci healthy)"
    echo "-- mem: $(free -m | sed -n 2p)"
    echo "-- avail_mib=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"
    sudo -n xpu-smi stats -d 0 2>&1 | grep -E 'GPU Memory Used|GPU Utilization' | head -2
    echo "-- xpu-smi ps: $(xpu-smi ps 2>&1 | grep -c 'No data')"
  }
}
snap before > "$GATE" 2>&1
RES0=$(sudo -n dmesg | grep -c 'Engine reset')
( while true; do echo "RAW,$(date +%s.%N)"; sudo -n xpu-smi stats -d 0 2>&1 || true; echo "RAWEND"; sleep 2; done ) >>"$RUN/mon.log" 2>&1 &
MON_PID=$!
( while true; do echo "$(date +%s.%N),avail_mib,$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"; sleep 2; done ) >>"$RUN/host_mem.log" 2>&1 &
MEM_PID=$!
cleanup() { set +e; kill "$MON_PID" "$MEM_PID" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT
{
  echo "=== p57 corrected-harness run $(date -Iseconds) ==="
  echo "bin=$BIN md5=$(md5sum $BIN)"
  echo "src=xpu_p57_fused_small_test.cpp md5=$(md5sum $R/src/xpu_p57_fused_small_test.cpp)"
  echo "dit_perf_opt.cpp md5=$(md5sum $R/src/dit_perf_opt.cpp)"
  echo "dit_perf_opt.hpp md5=$(md5sum $R/include/xpu_dit_perf_opt/dit_perf_opt.hpp)"
  echo "ASAN_OPTIONS=${ASAN_OPTIONS:-<unset>}"
  nvidia-smi 2>/dev/null | head -1 || true
  xpu-smi ps 2>&1 | head -4
  "$(command -v g++ || echo /usr/bin/g++ )" --version | head -1
  set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
} > "$RUN/env_snapshot.txt" 2>&1
export ASAN_OPTIONS="detect_leaks=0:halt_on_error=1:abort_on_error=0:handle_segv=1:handle_abort=1:print_stacktrace=1"
export SYCL_PI_LEVEL0_TRACING=0
z0=$(date +%s.%N)
# ONE process, ONE queue, ONE handle; timeout --signal=KILL; no loop.
timeout --signal=KILL "$TO" "$BIN" --suite > "$RUN/harness.log" 2>&1
rc=$?
z1=$(date +%s.%N)
echo "rc=$rc" > "$RUN/rc.txt"
echo "wall_s=$(echo "$z1 - $z0" | bc)" > "$RUN/wall.txt"
snap after >> "$GATE" 2>&1
echo "RESET_BEFORE=$RES0" >> "$RUN/gate.log"
echo "[p57] DONE rc=$rc wall=$(cat $RUN/wall.txt) -> $RUN"
