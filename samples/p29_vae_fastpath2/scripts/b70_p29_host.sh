#!/bin/bash
# host tests (g++, host stub) on B70
set -e
ROOT=/tmp/xuan-xpu-p29/work_p29
B=/tmp/xuan-xpu-p29/hostbuild; mkdir -p $B; cd $B
g++ -std=c++20 -O1 -I $ROOT -I $ROOT/xpu-vae-perf-opt/include -c $ROOT/xpu-vae-perf-opt/src/vae_perf_opt.cpp -o vpo_host.o 2>&1 | tail -5
g++ -std=c++20 -O1 -I $ROOT -I $ROOT/xpu-av-vd/include -I $ROOT/xpu-av-vd/src -I $ROOT/xpu-vae-perf-opt/include \
  $ROOT/xpu-av-vd/tests/test_av_vd_fastpath_wiring.cpp vpo_host.o -o test_wiring 2>&1 | tail -8
./test_wiring
g++ -std=c++20 -O1 -I $ROOT -I $ROOT/xpu-vae-perf-opt/include $ROOT/xpu-vae-perf-opt/tests/test_vae_perf_opt.cpp vpo_host.o -o test_vpo_host 2>&1 | tail -5
./test_vpo_host | tail -3
echo "=== compile xpu-av-vd (host, fastpath define, no oneDNN) ==="
g++ -std=c++20 -O1 -I $ROOT -I $ROOT/xpu-av-vd/include -I $ROOT/xpu-av-vd/src -I $ROOT/xpu-vae-perf-opt/include \
  -DXPU_AV_VD_USE_VAE_FASTPATH=1 -c $ROOT/xpu-av-vd/src/av_vd_xpu.cpp -o av_vd_host.o 2>&1 | tail -20 && echo AVVD_OK
echo "=== audio-vae-encode module ==="
g++ -std=c++20 -O1 -I $ROOT -I $ROOT/xpu-audio-vae-encode/include -I $ROOT/xpu-audio-vae-encode/src -I $ROOT/xpu-vae-perf-opt/include \
  -DXPU_AUDIO_VAE_ENCODE_USE_VAE_FASTPATH=1 -c $ROOT/xpu-audio-vae-encode/src/audio_vae_encode_xpu.cpp -o ave.o 2>&1 | tail -20 && echo AVE_OK
g++ -std=c++20 -O1 -I $ROOT -I $ROOT/xpu-audio-vae-encode/include -I $ROOT/xpu-audio-vae-encode/src \
  $ROOT/xpu-audio-vae-encode/tests/test_audio_vae_encode.cpp $ROOT/xpu-audio-vae-encode/src/sycl_kernels.cpp $ROOT/xpu-audio-vae-encode/src/audio_vae_encode_xpu.cpp -o test_ave 2>&1 | tail -5
./test_ave | tail -3
echo "=== video-vae-encode module ==="
g++ -std=c++20 -O1 -I $ROOT -I $ROOT/xpu-video-vae-encode/include -I $ROOT/xpu-video-vae-encode/src -I $ROOT/xpu-vae-perf-opt/include \
  -DXPU_VO_USE_VAE_FASTPATH=1 -c $ROOT/xpu-video-vae-encode/src/video_vae_encode_xpu.cpp -o vve.o 2>&1 | tail -20 && echo VVE_OK
