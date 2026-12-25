#!/usr/bin/env bash
set -uo pipefail
R=/tmp/xuan-xpu-p83
date -Iseconds
echo "tag=p83_vae_default_124f"
echo "P11_ATTN_MICRO=${P11_ATTN_MICRO:-<unset>} P11_ATTN_MICRO_ALIAS=${P11_ATTN_MICRO_ALIAS:-<unset>} P11_ATTN_MICRO_CHUNK=${P11_ATTN_MICRO_CHUNK:-<unset>} P10_VSCALE=${P10_VSCALE:-<unset>}"
echo "P10_VAE_TILE_SIZE=${P10_VAE_TILE_SIZE:-<unset>} P10_VAE_CONV3D_ANY=${P10_VAE_CONV3D_ANY:-<unset>} P10_VAE_WEIGHT_RESIDENT=${P10_VAE_WEIGHT_RESIDENT:-<unset>} P10_VAE_OVERLAP_AUDIO_MUX=${P10_VAE_OVERLAP_AUDIO_MUX:-<unset>} R9700_VAE_PROFILE=${R9700_VAE_PROFILE:-<unset>}"
md5sum "$R/build/libp10dit.so" "$R/work/xpu/phase11/p11_run.py" "$R/work/xpu/phase8/p8_run.py" "$R/work/xpu/phase6/p6_layout.py" "$R/p83_run_vae.sh"
sha256sum "$R/runs/p82_default_res8/out/final_latents.pt"
/home/imbelliz/h3-intel/.venv-xpu/bin/python -c "import torch; print(torch.__version__)"
