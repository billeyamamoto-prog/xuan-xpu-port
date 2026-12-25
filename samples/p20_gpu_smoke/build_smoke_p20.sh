#!/bin/bash
# Phase 20: build the GPU smoke binaries on B70 from the synced snapshot.
# Usage: bash build_smoke_p20.sh [P20_DIR]
set -u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
P20=${1:-/tmp/xuan-xpu-p20}
OUT=${2:-/tmp}
mkdir -p "$OUT"
cd "$P20" || exit 1
COMMON="-fsycl -O3 -std=c++20 -I xpu-superbuild/common -I p20_smoke"
echo "== elementwise"
icpx $COMMON -I xpu-elementwise/include p20_smoke/smoke_elementwise.cpp \
    xpu-elementwise/src/elementwise_xpu_sycl.cpp xpu-elementwise/src/elementwise_xpu.cpp \
    -o "$OUT/smoke_elementwise" || exit 1
echo "== fusion"
icpx $COMMON -I xpu-fusion/include -I xpu-fusion/src p20_smoke/smoke_fusion.cpp \
    p20_smoke/fusion_sycl.cpp xpu-fusion/src/sycl_fusion_kernels.cpp \
    xpu-fusion/src/xpu_fusion_xpu.cpp -o "$OUT/smoke_fusion" || exit 1
echo "== attn (bf16-attn, crashed on B70 in phase 20 — rebuild only)"
icpx $COMMON -I xpu-bf16-attn/include p20_smoke/smoke_attn.cpp \
    xpu-bf16-attn/src/xpu_bf16_attn.cpp -o "$OUT/smoke_attn" || exit 1
echo "built: $(ls -la $OUT)"
