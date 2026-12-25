#!/usr/bin/env bash
# Phase-5 measurement sequence on B70 (to be run inside /tmp/xuan-xpu-p5 with
# src/ = xpu/src and phase5/ = xpu/phase5, build/ from build_p5.sh).
#   source /opt/intel/oneapi/setvars.sh
#   bash phase5/run_p5.sh > p5_results.log 2>&1
# Each command is the same binary with env-selected dir/S/layer count; the
# reference data dirs (real64/real1024/real4096/real8192/real21504) are built
# by phase5/make_p5_real.py (owner venv read-only).
set -uo pipefail
B=./build/p5_dit_run
echo "# $(date -u +%FT%TZ) host=$(hostname) device=$(xpu-smi discovery 2>/dev/null | grep -m1 -i 'Card Name' || true)"
echo "## rotate-check (XPU weight rotation vs phase-3 torch rotation)"
P3_DIR=/tmp/xuan-xpu-p3/real $B rotate-check
echo "## layers-check S=64 3 layers"
P5_DIR=/tmp/xuan-xpu-p5/real64 P5_NLAYERS=3 $B layers-check
echo "## layers-check S=1024 3 layers"
P5_DIR=/tmp/xuan-xpu-p5/real1024 P5_NLAYERS=3 $B layers-check
echo "## isolated-check S=64 (50 layers, per-layer parity)"
P5_DIR=/tmp/xuan-xpu-p5/real64 P5_NLAYERS=50 $B isolated-check
echo "## isolated-check S=1024 (50 layers, per-layer parity)"
P5_DIR=/tmp/xuan-xpu-p5/real1024 P5_NLAYERS=50 $B isolated-check
echo "## final-check standalone S=64 (final_x.bf16, bf16 intermediate rounding)"
P5_DIR=/tmp/xuan-xpu-p5/real64 P5_FINAL_NO_LAYERS=1 $B final-check
echo "## forward S=64 50 layers + final layer"
P5_DIR=/tmp/xuan-xpu-p5/real64 P5_NLAYERS=50 P5_ITERS=1 $B forward
echo "## forward S=1024 50 layers + final layer"
P5_DIR=/tmp/xuan-xpu-p5/real1024 P5_NLAYERS=50 P5_ITERS=1 $B forward
echo "## layers-bench 50 layers S=64"
P5_DIR=/tmp/xuan-xpu-p5/real64 P5_NLAYERS=50 P5_ITERS=5 $B layers-bench | tail -2
echo "## layers-bench 50 layers S=1024"
P5_DIR=/tmp/xuan-xpu-p5/real1024 P5_NLAYERS=50 P5_ITERS=5 $B layers-bench | tail -2
echo "## layers-bench 50 layers S=4096"
P5_DIR=/tmp/xuan-xpu-p5/real4096 P5_NLAYERS=50 P5_ITERS=3 $B layers-bench | tail -2
echo "## layers-bench 50 layers S=8192"
P5_DIR=/tmp/xuan-xpu-p5/real8192 P5_NLAYERS=50 P5_ITERS=3 $B layers-bench | tail -2
echo "## layers-bench 50 layers S=21504"
P5_DIR=/tmp/xuan-xpu-p5/real21504 P5_NLAYERS=50 P5_ITERS=1 $B layers-bench | tail -2
echo "# done; gpu: $(sudo -n xpu-smi stats -d 0 2>/dev/null | grep 'Memory Used' | head -1)"
