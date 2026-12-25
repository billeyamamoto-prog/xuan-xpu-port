#!/bin/bash
# Phase 33 (item 110 follow-up): GPU gate for the video VAE encode hang.
# ONE GPU job at a time, one process, one in-order queue, hard timeout, and a
# stop condition on the first new xe Engine reset / zombie.  Pre/post:
#   uptime, zombie count, owner containers healthy, xpu-smi GPU util/mem,
#   dmesg "Engine reset" / Oops counts.
# The phase-32 static audit (CPU-only) excluded OOB in the scalar path and
# showed the launch batching never exceeds 98,304 work-items; this gate is for
# the first SAFE small-shape GPU check (17x32x32, then 17x64x64).
#
# Usage: OUTDIR=/tmp/p33_logs bash run_gated_p33.sh <timeout_s> <cmd...>
#
# Suggested sequence (one command per run; never loop):
#   OUTDIR=/tmp/p33_logs bash run_gated_p33.sh 90  ./smoke_video_encode_p33 "$CK" 17 32 32
#   OUTDIR=/tmp/p33_logs bash run_gated_p33.sh 180 ./smoke_video_encode_p33 "$CK" 17 64 64
#   OUTDIR=/tmp/p33_logs bash run_gated_p33.sh 120 ./p33_layer_probe "$CK" 17 32 32 3   # first 3 layers only
#
# If rc == 99 (new xe Engine reset), STOP: do not re-run; gather
# `sudo dmesg | tail -80`, the smokes pre/post snapshots, and the smoke's
# per-layer stderr trace (P31_VDBG=1) before touching the GPU again.
TMO=${1:?timeout seconds}; shift
OUTDIR=${OUTDIR:-/tmp/p33_logs}; mkdir -p "$OUTDIR"
TAG=$(basename "$1")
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
  echo "!! NEW xe ENGINE RESET — STOP GPU WORK (phase 33 stop condition)"
  sudo -n dmesg | tail -40
  exit 99
fi
if [ "$ZOM_AFTER" -gt "$ZOM_BEFORE" ]; then
  echo "!! NEW ZOMBIE — STOP GPU WORK (phase 33 stop condition)"
  exit 98
fi
exit "$RC"
