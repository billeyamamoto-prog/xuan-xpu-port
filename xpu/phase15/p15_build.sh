#!/bin/bash
# p15_build.sh — build the xpu-av-vd phase-15 prototype + driver on B70 (oneAPI 2026.2, dnnl 2026.1).
# Usage: ssh b70 'bash /tmp/xuan-xpu-p15/tools/p15_build.sh'
set -e
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
ROOT=/tmp/xuan-xpu-p15
cd $ROOT/build
icpx -fsycl -O3 -std=c++17 -I$ROOT/src/xpu-av-vd/include -I$ROOT/src/xpu-av-vd/src \
  -c $ROOT/src/xpu-av-vd/src/sycl_kernels.cpp -o sycl_kernels.o
icpx -fsycl -O3 -std=c++17 -I$ROOT/src/xpu-av-vd/include -I$ROOT/src/xpu-av-vd/src \
  -I/opt/intel/oneapi/dnnl/2026.1/include -c $ROOT/src/xpu-av-vd/src/av_vd_xpu.cpp -o av_vd_xpu.o
icpx -fsycl -O3 -std=c++17 -I$ROOT/src/xpu-av-vd/include -I$ROOT/src/xpu-av-vd/src \
  $ROOT/tools/p15_driver.cpp sycl_kernels.o av_vd_xpu.o \
  -L/opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -Wl,-rpath,/opt/intel/oneapi/dnnl/2026.1/lib -o p15_driver
echo "built $ROOT/build/p15_driver"
