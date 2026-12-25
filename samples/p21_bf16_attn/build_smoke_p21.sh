#!/bin/bash
# Phase 21: build the bf16-attn smoke binary on B70 from the synced snapshot.
# Run on B70. Usage: bash build_smoke_p21.sh [P21_DIR] [OUT_DIR]
set -u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
P21=${1:-/tmp/xuan-xpu-p21}
OUT=${2:-/tmp/p21bins}
mkdir -p "$OUT"
cd "$P21" || exit 1
echo "== smoke_attn (scalar no-SLM kernel, phase 21)"
icpx -fsycl -O3 -std=c++20 -I xpu-superbuild/common -I p21_smoke -I xpu-bf16-attn/include \
    p21_smoke/smoke_attn.cpp xpu-bf16-attn/src/xpu_bf16_attn.cpp \
    -o "$OUT/smoke_attn" || exit 1
ls -la "$OUT/smoke_attn"
echo "== CPU-only launch plan audit (no device touch)"
"$OUT/smoke_attn" --plan || exit 1
