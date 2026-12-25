#!/bin/bash
# Phase 19 (item 87): configure the xpu-superbuild snapshot on B70 with icpx -fsycl,
# oneAPI 2026.2, oneDNN 2026.1, using the snapshot's own cmake_shim (auto-detected by
# xpu-superbuild/cmake/module_config.cmake) and the b70 preset.
# Usage: bash configure_b70_p19.sh [/tmp/xuan-xpu-p19]
set -e
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
P19=${1:-/tmp/xuan-xpu-p19}
bash "$P19/xpu-superbuild/scripts/phase19_setup_shim.sh"
cd "$P19/xpu-superbuild"
rm -rf build/b70
cmake --preset b70
