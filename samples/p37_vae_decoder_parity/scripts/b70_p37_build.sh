#!/bin/bash
set -e
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
ROOT=/tmp/xuan-xpu-p37
B=$ROOT/build; mkdir -p $B; cd $B
W=$ROOT/work/xpu-av-vd; V=$ROOT/work/xpu-vae-perf-opt
D=/opt/intel/oneapi/dnnl/2026.1
icpx -fsycl -O3 -std=c++17 -I$W/include -I$W/src -c $W/src/sycl_kernels.cpp -o sycl_kernels.o
icpx -fsycl -O3 -std=c++17 -DXPU_AV_VD_USE_VAE_FASTPATH=1 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1 \
  -I$W/include -I$W/src -I$V/include -I$D/include -c $W/src/av_vd_xpu.cpp -o av_vd_xpu.o
icpx -fsycl -O3 -std=c++20 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1 -I$V/include -I$D/include \
  -c $V/src/vae_perf_opt.cpp -o vae_perf_opt.o
icpx -fsycl -O3 -std=c++17 -DXPU_AV_VD_USE_VAE_FASTPATH=1 -I$W/include -I$W/src -I$V/include \
  $ROOT/scripts/p37_vd_gold.cpp sycl_kernels.o av_vd_xpu.o vae_perf_opt.o \
  -L$D/lib -ldnnl -Wl,-rpath,$D/lib -o p37_vd_gold
icpx -fsycl -O3 -std=c++17 -DXPU_AV_VD_USE_VAE_FASTPATH=1 -I$W/include -I$W/src -I$V/include \
  $ROOT/scripts/smoke_audio_fastpath.cpp sycl_kernels.o av_vd_xpu.o vae_perf_opt.o \
  -L$D/lib -ldnnl -Wl,-rpath,$D/lib -o smoke_audio_fastpath
icpx -fsycl -O3 -std=c++17 -DXPU_AV_VD_USE_VAE_FASTPATH=1 -I$W/include -I$W/src -I$V/include \
  $ROOT/scripts/smoke_vd_real.cpp sycl_kernels.o av_vd_xpu.o vae_perf_opt.o \
  -L$D/lib -ldnnl -Wl,-rpath,$D/lib -o smoke_vd_real
echo BUILT_P37
