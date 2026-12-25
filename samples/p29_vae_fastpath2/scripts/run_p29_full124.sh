#!/bin/bash
OUTDIR=/tmp/xuan-xpu-p29/logs bash /tmp/xuan-xpu-p29/scripts/run_gated_p28.sh 2400 /tmp/xuan-xpu-p29/build/tile/smoke_vd_full /home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors 37 84 48 fast
echo "wrapper rc=$?"
