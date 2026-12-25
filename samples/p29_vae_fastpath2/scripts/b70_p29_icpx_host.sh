#!/bin/bash
# icpx -fsycl compile test for phase29 modified trees
set -e
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
ROOT=/tmp/xuan-xpu-p29/work_p29
B=/tmp/xuan-xpu-p29/icpxbuild; mkdir -p $B; cd $B
D=/opt/intel/oneapi/dnnl/2026.1
echo "--- av-vd sycl kernels"
icpx -fsycl -O3 -std=c++17 -I$ROOT/xpu-av-vd/include -I$ROOT/xpu-av-vd/src -c $ROOT/xpu-av-vd/src/sycl_kernels.cpp -o sycl_kernels.o 2>&1 | tail -5 && echo SK_OK
echo "--- av-vd host (fastpath on, oneDNN on)"
icpx -fsycl -O3 -std=c++17 -DXPU_AV_VD_USE_VAE_FASTPATH=1 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1 \
  -I$ROOT/xpu-av-vd/include -I$ROOT/xpu-av-vd/src -I$ROOT/xpu-vae-perf-opt/include -I$D/include \
  -c $ROOT/xpu-av-vd/src/av_vd_xpu.cpp -o av_vd_xpu.o 2>&1 | tail -25 && echo AVVD_OK
echo "--- vae-perf-opt"
icpx -fsycl -O3 -std=c++20 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1 -I$ROOT/xpu-vae-perf-opt/include -I$D/include \
  -c $ROOT/xpu-vae-perf-opt/src/vae_perf_opt.cpp -o vae_perf_opt.o 2>&1 | tail -5 && echo VPO_OK
echo "--- audio-vae-encode module (fastpath on)"
icpx -fsycl -O3 -std=c++20 -DXPU_AUDIO_VAE_ENCODE_USE_VAE_FASTPATH=1 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1 \
  -I$ROOT/xpu-audio-vae-encode/include -I$ROOT/xpu-audio-vae-encode/src -I$ROOT/xpu-vae-perf-opt/include -I$D/include \
  -c $ROOT/xpu-audio-vae-encode/src/audio_vae_encode_xpu.cpp -o ave.o 2>&1 | tail -25 && echo AVE_OK
echo "--- audio-vae-encode kernels"
icpx -fsycl -O3 -std=c++20 -I$ROOT/xpu-audio-vae-encode/include -I$ROOT/xpu-audio-vae-encode/src -c $ROOT/xpu-audio-vae-encode/src/sycl_kernels.cpp -o ave_k.o 2>&1 | tail -5 && echo AVEK_OK
echo "--- video-vae-encode module (fastpath on)"
icpx -fsycl -O3 -std=c++20 -DXPU_VO_USE_VAE_FASTPATH=1 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1 \
  -I$ROOT/xpu-video-vae-encode/include -I$ROOT/xpu-video-vae-encode/src -I$ROOT/xpu-vae-perf-opt/include -I$D/include \
  -c $ROOT/xpu-video-vae-encode/src/video_vae_encode_xpu.cpp -o vve.o 2>&1 | tail -25 && echo VVE_OK
