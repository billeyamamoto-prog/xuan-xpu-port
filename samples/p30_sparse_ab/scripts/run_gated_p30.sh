#!/bin/bash
# Phase 30: run ONE GPU job at a time with pre/post safety snapshots.
# Usage: OUTDIR=... TMO=... bash run_gated_p30.sh <label> <binary> [args...]
#   - pre:  date, uptime, xpu-smi (util/mem/power/temp), zombie, healthy
#           containers, xe Engine-reset / Oops / Faulted Address counts
#   - run:  timeout $TMO <binary> [args...] 2>&1 | tee <label>_output.txt
#   - post: same snapshot; reset grew -> rc 99 (STOP), zombie grew -> rc 98.
# Never retries; single process, single in-order queue (the driver's job).
LABEL=${1:?usage: run_gated_p30.sh <label> <binary> [args...]}
shift
BIN=${1:?missing binary}
shift
OUTDIR=${OUTDIR:-/tmp/xuan-xpu-p30/logs}
TMO=${TMO:-120}
mkdir -p "$OUTDIR"
pre() {
  date -u +%FT%TZ
  uptime
  sudo -n xpu-smi stats -d 0 2>&1 | grep -E "GPU Utilization|Compute Engines|GPU Memory Used|GPU Power|GPU Core Temperature" | head -6
  echo "zombie=$(ps -eo stat | grep -c '^Z')"
  echo "healthy=$(sudo -n docker ps --format '{{.Names}} {{.Status}}' | grep -ci healthy)"
  echo "reset_count=$(sudo -n dmesg | grep -c 'Engine reset')"
  echo "fault_count=$(sudo -n dmesg | grep -ci 'Faulted Address')"
  echo "oops_count=$(sudo -n dmesg | grep -ciE 'Oops|general protection fault')"
}
echo "== pre"; pre | tee "$OUTDIR/${LABEL}_pre.txt"
RESET_BEFORE=$(sudo -n dmesg | grep -c 'Engine reset')
ZOM_BEFORE=$(ps -eo stat | grep -c '^Z')
FAULT_BEFORE=$(sudo -n dmesg | grep -ci 'Faulted Address')
timeout "$TMO" "$BIN" "$@" 2>&1 | tee "$OUTDIR/${LABEL}_output.txt"
RC=${PIPESTATUS[0]}
echo "rc=$RC"
echo "== post"; pre | tee "$OUTDIR/${LABEL}_post.txt"
RESET_AFTER=$(sudo -n dmesg | grep -c 'Engine reset')
ZOM_AFTER=$(ps -eo stat | grep -c '^Z')
FAULT_AFTER=$(sudo -n dmesg | grep -ci 'Faulted Address')
echo "dmesg Engine reset: before=$RESET_BEFORE after=$RESET_AFTER | FaultedAddress before=$FAULT_BEFORE after=$FAULT_AFTER"
if [ "$RESET_AFTER" -ne "$RESET_BEFORE" ] || [ "$FAULT_AFTER" -ne "$FAULT_BEFORE" ]; then
  echo "!! NEW xe ENGINE RESET / FAULT — STOP GPU WORK (phase 30 stop condition)"
  sudo -n dmesg | tail -25
  exit 99
fi
if [ "$ZOM_AFTER" -gt "$ZOM_BEFORE" ]; then
  echo "!! NEW ZOMBIE — STOP GPU WORK (phase 30 stop condition)"
  exit 98
fi
exit "$RC"
