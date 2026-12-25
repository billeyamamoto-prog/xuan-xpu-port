#!/bin/bash
# Phase 22: run the two module host tests + the superbuild ctest suite (CPU only).
# Usage: bash run_host_tests_p22.sh [/tmp/xuan-xpu-p22]
set -e
P22=${1:-/tmp/xuan-xpu-p22}
B=$P22/xpu-superbuild/build/b70
LOGS=$P22/logs; mkdir -p "$LOGS"
"$B/xpu_vae_perf_opt/xpu_vae_perf_opt_test" > "$LOGS/p22_host_test_xpu_vae_perf_opt.txt" 2>&1 || true
"$B/xpu_sparse_attn/xpu_sparse_attn_test"   > "$LOGS/p22_host_test_xpu_sparse_attn.txt" 2>&1 || true
(cd "$B" && ctest --output-on-failure > "$LOGS/p22_ctest.txt" 2>&1) || true
tail -2 "$LOGS/p22_host_test_xpu_vae_perf_opt.txt"
tail -2 "$LOGS/p22_host_test_xpu_sparse_attn.txt"
tail -4 "$LOGS/p22_ctest.txt"
