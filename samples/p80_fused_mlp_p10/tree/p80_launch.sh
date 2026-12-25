#!/usr/bin/env bash
cd /tmp/xuan-xpu-p80
export P10_VSCALE=0.000244140625
export P11_ATTN_MICRO=0
export P10_USE_FUSED_MLP=1
export P10_USE_FUSED_KV=0
export P10_FUSED_FC1_F32=0
export P68_OPT_FAST=1
export P68_OPT_TILE=1
export P71_OPT_PAR=1
export P68_OPT_WARMUP=1
export P69_KV_SLM_CAP=65536
export P69_MLP_SLM_CAP=131072
export P66_PROFILE_MAIN=1
export P66_PROFILE=1
export P66_PROFILE_VERBOSE=1
exec bash ./p80_run_cell.sh p80_mlp_only_step1 600 1 res_multistep 0
