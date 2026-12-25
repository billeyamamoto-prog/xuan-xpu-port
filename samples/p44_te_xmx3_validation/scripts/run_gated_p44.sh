#!/bin/bash
# Phase 26: run ONE GPU job at a time with pre/post safety snapshots.
# Usage: bash run_gated_p26.sh <label> <timeout_s> <binary> [args...]
#   - pre:  uptime, xpu-smi (util/mem/power/temp), zombie count, healthy
#           containers, xe Engine reset count, dmesg Oops count
#   - run:  timeout <timeout_s> <binary> [args...] 2>&1 | tee <label>_output.txt
#   - post: same snapshot; if Engine reset count grew -> rc 99 (STOP), print
#           dmesg tail; if zombie count grew -> rc 98 (STOP).
# No other GPU work is started.  The script never retries.
LABEL=${1:?usage: run_gated_p26.sh <label> <timeout_s> <binary> [args...]}
shift
TMO=${1:?missing timeout}
shift
BIN=${1:?missing binary}
shift
OUTDIR=${OUTDIR:-/tmp/xuan-xpu-p26/logs}
mkdir -p "$OUTDIR"
pre() {
  date -u +%FT%TZ
  uptime
  sudo -n xpu-smi stats -d 0 2>&1 | grep -E "GPU Utilization|Compute Engines|GPU Memory Used|GPU Power|GPU Core Temperature" | head -6
  echo "zombie=$(ps -eo stat | grep -c '^Z')"
  echo "healthy=$(sudo -n docker ps --format '{{.Names}} {{.Status}}' | grep -ci healthy)"
  echo "reset_count=$(sudo -n dmesg | grep -c 'Engine reset')"
  echo "oops_count=$(sudo -n dmesg | grep -ciE 'Oops|general protection fault')"
}
echo "== pre"; pre | tee "$OUTDIR/${LABEL}_pre.txt"
RESET_BEFORE=$(sudo -n dmesg | grep -c 'Engine reset')
ZOM_BEFORE=$(ps -eo stat | grep -c '^Z')
timeout "$TMO" "$BIN" "$@" 2>&1 | tee "$OUTDIR/${LABEL}_output.txt"
RC=${PIPESTATUS[0]}
echo "rc=$RC"
echo "== post"; pre | tee "$OUTDIR/${LABEL}_post.txt"
RESET_AFTER=$(sudo -n dmesg | grep -c 'Engine reset')
ZOM_AFTER=$(ps -eo stat | grep -c '^Z')
echo "dmesg Engine reset count: before=$RESET_BEFORE after=$RESET_AFTER"
if [ "$RESET_AFTER" -ne "$RESET_BEFORE" ]; then
  echo "!! NEW xe ENGINE RESET — STOP GPU WORK (phase 26 stop condition)"
  sudo -n dmesg | tail -25
  exit 99
fi
if [ "$ZOM_AFTER" -gt "$ZOM_BEFORE" ]; then
  echo "!! NEW ZOMBIE — STOP GPU WORK (phase 26 stop condition)"
  exit 98
fi
exit "$RC"
