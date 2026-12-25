#!/bin/bash
# poll xpu-smi util during a run: usage poll_xpu.sh <outfile> <seconds>
OUT=$1; N=${2:-10}
for i in $(seq 1 $N); do
  sudo -n xpu-smi stats -d 0 2>/dev/null | grep -E "GPU Utilization|Compute Engines Util|GPU Power|GPU Memory Used" | awk -v t=$(date +%s.%N) '{print t, $0}' >> "$OUT"
  sleep 0.3
done
