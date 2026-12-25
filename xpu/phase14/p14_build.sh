#!/bin/bash
# p14_build.sh — build xpu-video-vae-encode prototype + driver on B70 (oneAPI 2026.2.1).
# Usage: ssh b70 'bash /tmp/xuan-xpu-p14/tools/p14_build.sh'
set -e
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
ROOT=/tmp/xuan-xpu-p14
cd $ROOT/build
icpx -fsycl -O3 -std=c++17 -I$ROOT/src/xpu-video-vae-encode/include -I$ROOT/src/xpu-video-vae-encode/src \
  -c $ROOT/src/xpu-video-vae-encode/src/sycl_kernels.cpp -o sycl_kernels.o
icpx -fsycl -O3 -std=c++17 -I$ROOT/src/xpu-video-vae-encode/include -I$ROOT/src/xpu-video-vae-encode/src \
  -c $ROOT/src/xpu-video-vae-encode/src/enc_planners.cpp -o enc_planners.o
icpx -fsycl -O3 -std=c++17 -I$ROOT/src/xpu-video-vae-encode/include -I$ROOT/src/xpu-video-vae-encode/src \
  -c $ROOT/src/xpu-video-vae-encode/src/video_vae_encode_xpu.cpp -o video_vae_encode_xpu.o
icpx -fsycl -O3 -std=c++17 -I$ROOT/src/xpu-video-vae-encode/include -I$ROOT/src/xpu-video-vae-encode/src \
  -I/opt/intel/oneapi/dnnl/2026.1/include -c $ROOT/src/xpu-video-vae-encode/src/enc_onednn.cpp -o enc_onednn.o
icpx -fsycl -O3 -std=c++17 -I$ROOT/src/xpu-video-vae-encode/include -I$ROOT/src/xpu-video-vae-encode/src \
  $ROOT/tools/p14_driver.cpp sycl_kernels.o enc_planners.o enc_onednn.o video_vae_encode_xpu.o \
  -L/opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -Wl,-rpath,/opt/intel/oneapi/dnnl/2026.1/lib -o p14_driver
echo "built $ROOT/build/p14_driver"
