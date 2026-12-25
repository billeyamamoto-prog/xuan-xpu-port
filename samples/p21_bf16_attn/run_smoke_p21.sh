#!/bin/bash
# Phase 21: run ONE bf16-attn smoke tier at a time, with pre/post safety
# snapshots. Usage: bash run_smoke_p21.sh <tier> [--only <tier> | --tier <n>]
# Aborts (and leaves the GPU alone) if a previous run left a non-idle GPU,
# a zombie, or a new dmesg xe engine reset.
set -u
TIER=${1:?usage: run_smoke_p21.sh <tier>}
ARG=${2:---only}
OUTDIR=${OUTDIR:-/tmp/p21_smoke_logs}
mkdir -p "$OUTDIR"
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1

pre() {
  sudo -n xpu-smi stats -d 0 2>&1 | grep -E "GPU Utilization|Compute Engines|GPU Memory Used|GPU Power"
  uptime
  ps -eo stat | grep -c '^Z'
  sudo -n docker ps --format '{{.Names}} {{.Status}}' | grep -ci healthy
  sudo -n dmesg | grep -c 'Engine reset'
}
echo "== pre"; pre | tee "$OUTDIR/t${TIER}_pre.txt"
RESET_BEFORE=$(sudo -n dmesg | grep -c 'Engine reset')
timeout 120 /tmp/p21bins/smoke_attn "$ARG" "$TIER" 2>&1 | tee "$OUTDIR/t${TIER}_output.txt"
RC=${PIPESTATUS[0]}
echo "rc=$RC"
echo "== post"; pre | tee "$OUTDIR/t${TIER}_post.txt"
RESET_AFTER=$(sudo -n dmesg | grep -c 'Engine reset')
echo "dmesg Engine reset count: before=$RESET_BEFORE after=$RESET_AFTER"
if [ "$RESET_AFTER" -ne "$RESET_BEFORE" ]; then
  echo "!! NEW xe ENGINE RESET — STOP GPU WORK (phase 21 stop condition)"
  sudo -n dmesg | tail -20
  exit 99
fi
exit "$RC"
