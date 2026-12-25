#!/bin/bash
# Phase 23: run ONE vae-perf-opt GPU smoke op at a time (one process, one
# queue), with pre/post xpu-smi / dmesg / zombie safety snapshots.
# Usage: bash run_smoke_op.sh <op>
# Aborts (leaves the GPU alone) if a new xe Engine reset appears.
OP=${1:?usage: run_smoke_op.sh <op>}
OUTDIR=${OUTDIR:-/tmp/p23_smoke_logs}
mkdir -p "$OUTDIR"
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
set -u
export LD_LIBRARY_PATH=/opt/intel/oneapi/dnnl/2026.1/lib:${LD_LIBRARY_PATH:-}

pre() {
  sudo -n xpu-smi stats -d 0 2>&1 | grep -E "GPU Utilization|Compute Engines|GPU Memory Used|GPU Power"
  uptime
  echo "zombie=$(ps -eo stat | grep -c '^Z')"
  echo "healthy=$(sudo -n docker ps --format '{{.Names}} {{.Status}}' | grep -ci healthy)"
  echo "reset_count=$(sudo -n dmesg | grep -c 'Engine reset')"
}
echo "== pre"; pre | tee "$OUTDIR/${OP}_pre.txt"
RESET_BEFORE=$(sudo -n dmesg | grep -c 'Engine reset')
ZOM_BEFORE=$(ps -eo stat | grep -c '^Z')
timeout 180 /tmp/p23bins/smoke_vpo "$OP" 2>&1 | tee "$OUTDIR/${OP}_output.txt"
RC=${PIPESTATUS[0]}
echo "rc=$RC"
echo "== post"; pre | tee "$OUTDIR/${OP}_post.txt"
RESET_AFTER=$(sudo -n dmesg | grep -c 'Engine reset')
ZOM_AFTER=$(ps -eo stat | grep -c '^Z')
echo "dmesg Engine reset count: before=$RESET_BEFORE after=$RESET_AFTER"
if [ "$RESET_AFTER" -ne "$RESET_BEFORE" ]; then
  echo "!! NEW xe ENGINE RESET — STOP GPU WORK (phase 23 stop condition)"
  sudo -n dmesg | tail -20
  exit 99
fi
if [ "$ZOM_AFTER" -gt "$ZOM_BEFORE" ]; then
  echo "!! NEW ZOMBIE — STOP GPU WORK (phase 23 stop condition)"
  exit 98
fi
exit "$RC"
