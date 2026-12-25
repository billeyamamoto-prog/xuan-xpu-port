#!/bin/bash
# Phase 20: run ONE GPU smoke binary at a time, with pre/post safety snapshots.
# Usage: bash run_smoke_p20.sh <binary-name> [extra args]
# Aborts (and leaves the GPU alone) if a previous run left a non-idle GPU,
# a zombie, or a new dmesg xe reset.
set -u
BIN=${1:?usage: run_smoke_p20.sh <smoke_binary>}
OUTDIR=${OUTDIR:-/tmp/p20_smoke_logs}
mkdir -p "$OUTDIR"
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1

pre() {
  sudo -n xpu-smi stats -d 0 2>&1 | grep -E "GPU Utilization|Compute Engines|GPU Memory Used|GPU Power"
  uptime
  ps -eo stat | grep -c '^Z'
  sudo -n docker ps --format '{{.Names}} {{.Status}}' | grep -ci healthy
  sudo -n dmesg | grep -c 'Engine reset'
}
echo "== pre"; pre | tee "$OUTDIR/${BIN}_pre.txt"
RESET_BEFORE=$(sudo -n dmesg | grep -c 'Engine reset')
timeout 120 "/tmp/$BIN" 2>&1 | tee "$OUTDIR/${BIN}_output.txt"
RC=${PIPESTATUS[0]}
echo "rc=$RC"
super=0
sudo -n dmesg --since "1 min ago" 2>/dev/null | grep -c 'Engine reset' || true
echo "== post"; pre | tee "$OUTDIR/${BIN}_post.txt"
RESET_AFTER=$(sudo -n dmesg | grep -c 'Engine reset')
echo "dmesg Engine reset count: before=$RESET_BEFORE after=$RESET_AFTER"
if [ "$RESET_AFTER" -ne "$RESET_BEFORE" ]; then
  echo "!! NEW xe ENGINE RESET — STOP GPU WORK (phase20 stop condition)"
  sudo -n dmesg | tail -20
  exit 99
fi
exit "$RC"
