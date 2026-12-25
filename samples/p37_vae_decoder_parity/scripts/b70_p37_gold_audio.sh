#!/bin/bash
# Phase 37 gold: audio VAE decode for t=2/39/124 with the vendor ComfyUI (CPU f32, read-only).
set -e
cd /home/imbelliz/h3-intel/vendor/ComfyUI
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
PY=~/h3-intel/.venv-xpu/bin/python
T=/tmp/xuan-xpu-p37
for t in 2 39 124; do
  PYTHONPATH=.:$T/tools $PY $T/tools/p15_gold_audio.py decode --latents $T/data/in/audio_z_comfy_t$t.bin --out $T/data/gold_audio_t$t.bin --layout comfy 2>&1 | tail -2
done
