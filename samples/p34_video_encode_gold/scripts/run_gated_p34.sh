#!/bin/bash
# Phase 34 (item 112): GPU gate for the video VAE encode gold parity / larger shape.
# ONE GPU job at a time, one process, one in-order queue, hard timeout, and a
# stop condition on the first new xe Engine reset / zombie.  Pre/post:
#   uptime, zombie count, owner containers healthy, xpu-smi GPU util/mem,
#   dmesg "Engine reset" / Oops counts.
# Usage: OUTDIR=/tmp/p34_logs bash run_gated_p34.sh <timeout_s> <cmd...>
# rc 99 (new Engine reset) / 98 (new zombie) => STOP GPU WORK.
TMO=${1:?timeout seconds}; shift
OUTDIR=${OUTDIR:-/tmp/p34_logs}; mkdir -p "$OUTDIR"
TAG=$(basename "$1")
TAG=${TAG}_${P34_TAG:-run}
pre() {
  sudo -n xpu-smi stats -d 0 2>&1 | grep -E "GPU Utilization|Compute Engines|GPU Memory Used|GPU Power" | head -5
  uptime
  echo "zombie=$(ps -eo stat | grep -c '^Z')"
  echo "healthy=$(sudo -n docker ps --format '{{.Names}} {{.Status}}' | grep -ci healthy)"
  echo "reset_count=$(sudo -n dmesg | grep -c 'Engine reset')"
  echo "oops_count=$(sudo -n dmesg | grep -ci Oops)"
}
echo "== pre" | tee "$OUTDIR/${TAG}_pre.txt"
pre | tee -a "$OUTDIR/${TAG}_pre.txt"
RESET_BEFORE=$(sudo -n dmesg | grep -c 'Engine reset')
ZOM_BEFORE=$(ps -eo stat | grep -c '^Z')
timeout "$TMO" "$@" 2>&1 | tee "$OUTDIR/${TAG}_output.txt"
RC=${PIPESTATUS[0]}
echo "rc=$RC"
echo "== post" | tee "$OUTDIR/${TAG}_post.txt"
pre | tee -a "$OUTDIR/${TAG}_post.txt"
RESET_AFTER=$(sudo -n dmesg | grep -c 'Engine reset')
ZOM_AFTER=$(ps -eo stat | grep -c '^Z')
echo "dmesg Engine reset: before=$RESET_BEFORE after=$RESET_AFTER"
if [ "$RESET_AFTER" -ne "$RESET_BEFORE" ]; then
  echo "!! NEW xe ENGINE RESET — STOP GPU WORK (phase 34 stop condition)"
  sudo -n dmesg | tail -40
  exit 99
fi
if [ "$ZOM_AFTER" -gt "$ZOM_BEFORE" ]; then
  echo "!! NEW ZOMBIE — STOP GPU WORK (phase 34 stop condition)"
  exit 98
fi
exit "$RC"
