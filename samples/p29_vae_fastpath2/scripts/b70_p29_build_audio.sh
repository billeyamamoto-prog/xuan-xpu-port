#!/bin/bash
set -e
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
ROOT=/tmp/xuan-xpu-p29/work_p29
B=/tmp/xuan-xpu-p29/icpxbuild; mkdir -p $B; cd $B
D=/opt/intel/oneapi/dnnl/2026.1
icpx -fsycl -O3 -std=c++17 -I$ROOT/xpu-av-vd/include -I$ROOT/xpu-av-vd/src -c $ROOT/xpu-av-vd/src/sycl_kernels.cpp -o sycl_kernels.o
icpx -fsycl -O3 -std=c++17 -DXPU_AV_VD_USE_VAE_FASTPATH=1 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1 \
  -I$ROOT/xpu-av-vd/include -I$ROOT/xpu-av-vd/src -I$ROOT/xpu-vae-perf-opt/include -I$D/include \
  -c $ROOT/xpu-av-vd/src/av_vd_xpu.cpp -o av_vd_xpu.o
icpx -fsycl -O3 -std=c++20 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1 -I$ROOT/xpu-vae-perf-opt/include -I$D/include \
  -c $ROOT/xpu-vae-perf-opt/src/vae_perf_opt.cpp -o vae_perf_opt.o
icpx -fsycl -O3 -std=c++17 -DXPU_AV_VD_USE_VAE_FASTPATH=1 -I$ROOT/xpu-av-vd/include -I$ROOT/xpu-av-vd/src -I$ROOT/xpu-vae-perf-opt/include \
  $ROOT/xpu-av-vd/tests/smoke_audio_fastpath.cpp sycl_kernels.o av_vd_xpu.o vae_perf_opt.o \
  -L$D/lib -ldnnl -Wl,-rpath,$D/lib -o smoke_audio_fastpath
echo BUILT_AUDIO_SMOKE
