#!/bin/bash
# sample xpu-smi GPU util / memory current values (for peak tracking)
OUT=${1:-/tmp/xuan-xpu-p26/logs/vrammon.txt}
: > "$OUT"
while true; do
  L1=$(sudo -n xpu-smi stats -d 0 2>/dev/null | grep "GPU Memory Used" | sed "s/.*current: *//")
  L2=$(sudo -n xpu-smi stats -d 0 2>/dev/null | grep "GPU Utilization" | sed "s/.*current: *//")
  U=$(sudo -n xpu-smi stats -d 0 2>/dev/null | grep "Compute Engines" | sed "s/.*Tile 0: *//")
  echo "$(date +%T) mem_mib=${L1:-0} $L2" >> "$OUT"
  sleep 1
done
