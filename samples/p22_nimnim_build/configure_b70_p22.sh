#!/bin/bash
# Phase 22: configure the superbuild on B70 with the b70 preset (oneAPI 2026.2.1,
# oneDNN 2026.1, icpx; CPU-only — no GPU device is touched by configure/build).
# Usage: bash configure_b70_p22.sh [/tmp/xuan-xpu-p22]
set -e
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
P22=${1:-/tmp/xuan-xpu-p22}
bash "$P22/xpu-superbuild/scripts/phase19_setup_shim.sh"     # oneDNN package copy -> cmake_shim/dnnl
cd "$P22/xpu-superbuild"
rm -rf build/b70
cmake --preset b70
# Expected: configure exit 0; XPU_USE_ONEDNN=ON + XPU_USE_XMX_KERNELS=ON for
# the xpu_vae_perf_opt_sycl target (flags.make), and 63 build targets.
