#!/bin/bash
# sample xpu-smi stats repeatedly while a GPU job runs (read-only)
for i in $(seq 1 ${2:-40}); do
  sudo -n xpu-smi stats -d 0 2>/dev/null | grep -E "GPU Utilization|Compute Engines Util" | tr "\n" " "; echo "| t=$i"
  sleep 0.4
done > "$1" &
