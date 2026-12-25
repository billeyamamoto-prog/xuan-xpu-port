#!/bin/bash
# p34_vram_poll.sh — sample xpu-smi GPU Memory Used / util while a GPU job runs (peak capture).
# Usage: OUT=/tmp/p34_logs/mem_poll.txt DUR=300 bash p34_vram_poll.sh
OUT=${OUT:-/tmp/p34_logs/mem_poll.txt}
DUR=${DUR:-300}
END=$(( $(date +%s) + DUR ))
: > "$OUT"
while [ "$(date +%s)" -lt "$END" ]; do
  L=$(sudo -n xpu-smi stats -d 0 2>/dev/null | grep -E "GPU Utilization|GPU Memory Used|GPU Power" | tr -s ' ' | tr '\n' ' ')
  echo "$(date +%s) $L" >> "$OUT"
  sleep 0.2
done
