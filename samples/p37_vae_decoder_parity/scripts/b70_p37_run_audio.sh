#!/bin/bash
# p37 audio decode parity: gold vs base vs fast (comfy layout input, real ckpt).
set -u
ROOT=/tmp/xuan-xpu-p37
CKPT=/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors
OUT=$ROOT/logs
mkdir -p $OUT $ROOT/data/out
for t in 2 39 124; do
  for fast in 0 1; do
    TAG=audio_decode_t${t}_fast${fast}
    OUTDIR=$OUT bash $ROOT/scripts/run_gated_p28.sh 600 \
      $ROOT/build/p37_vd_gold audio $CKPT $ROOT/data/in/audio_z_comfy_t$t.bin $ROOT/data/out/${TAG}.bin $t $fast --comfy 2>&1 | tee $ROOT/scripts/_wrap_$TAG.txt | tail -4
    echo "$TAG rc=$?"
  done
done
