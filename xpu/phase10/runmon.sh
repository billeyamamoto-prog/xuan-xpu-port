#!/usr/bin/env bash
# Phase-10 monitor wrapper: sample xpu-smi (GPU util / memory used) every 2 s while
# running "$@" and print the peak.  Usage: runmon.sh <log> <cmd...>
log=$1; shift
( while true; do v=$(sudo -n xpu-smi stats -d 0 2>/dev/null | grep -E "GPU Utilization|Memory Used" | sed -E 's/.*:\s+//' | tr '\n' ' '); echo "$(date +%T) $v"; sleep 2; done ) > "$log" 2>&1 &
mon=$!
"$@"; rc=$?
sleep 2; kill -9 $mon 2>/dev/null
echo "exit=$rc"; awk '{print}' "$log" | sort -k3 -n | tail -1
