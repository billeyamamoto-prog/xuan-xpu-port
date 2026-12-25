#!/bin/bash
# Phase 37: run ONE GPU job at a time with pre/post xpu-smi / dmesg / zombie /
# container-health snapshots, tagged logs.  Aborts (rc 99/98) on new xe engine
# reset / zombie.
# Usage: TAG=<tag> OUTDIR=<dir> bash run_gated_p37.sh <timeout_s> <cmd...>
TMO=${1:?timeout seconds}; shift
OUTDIR=${OUTDIR:-/tmp/p37_logs}; mkdir -p "$OUTDIR"
TAG=${TAG:-$(basename "$1")}
pre() {
  sudo -n xpu-smi stats -d 0 2>&1 | grep -E "GPU Utilization|Compute Engines|GPU Memory Used|GPU Power" | head -5
  uptime
  echo "zombie=$(ps -eo stat | grep -c '^Z')"
  echo "healthy=$(sudo -n docker ps --format '{{.Names}} {{.Status}}' | grep -ci healthy)"
  echo "reset_count=$(sudo -n dmesg | grep -c 'Engine reset')"
  echo "oops_count=$(sudo -n dmesg | grep -ci Oops)"
}
echo "== pre"; pre | tee "$OUTDIR/${TAG}_pre.txt"
RESET_BEFORE=$(sudo -n dmesg | grep -c 'Engine reset')
ZOM_BEFORE=$(ps -eo stat | grep -c '^Z')
timeout "$TMO" "$@" 2>&1 | tee "$OUTDIR/${TAG}_output.txt"
RC=${PIPESTATUS[0]}
echo "rc=$RC"
echo "== post"; pre | tee "$OUTDIR/${TAG}_post.txt"
RESET_AFTER=$(sudo -n dmesg | grep -c 'Engine reset')
ZOM_AFTER=$(ps -eo stat | grep -c '^Z')
echo "dmesg Engine reset: before=$RESET_BEFORE after=$RESET_AFTER"
if [ "$RESET_AFTER" -ne "$RESET_BEFORE" ]; then
  echo "!! NEW xe ENGINE RESET — STOP GPU WORK (phase 37 stop condition)"
  sudo -n dmesg | tail -25
  exit 99
fi
if [ "$ZOM_AFTER" -gt "$ZOM_BEFORE" ]; then
  echo "!! NEW ZOMBIE — STOP GPU WORK (phase 37 stop condition)"
  exit 98
fi
exit "$RC"
