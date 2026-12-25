#!/bin/bash
# Phase 19: run every host-stub test executable in the b70 build tree (CPU only,
# no GPU kernel) and record the outputs. Also runs ctest for the 13 registered tests.
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
P19=${1:-/tmp/xuan-xpu-p19}
OUT=${2:-$P19/logs/host_test_outputs_p19.txt}
cd "$P19/xpu-superbuild/build/b70" || exit 1
: > "$OUT"
for f in ./xpu_addguide_reinject_sycl_kernels/xpu_addguide_reinject_sycl_kernels_test \
         ./xpu_audio_vae_encode/xpu_audio_vae_encode_test \
         ./xpu_cli_runner/xpu_cli_runner_test \
         ./xpu_conditioning_elementwise_sycl_kernels/xpu_conditioning_elementwise_sycl_kernels_test \
         ./xpu_conditioning/xpu_conditioning_test \
         ./xpu_controlnet/xpu_controlnet_test \
         ./xpu_cross_attn_grounding/xpu_cross_attn_grounding_test \
         ./xpu_elementwise/xpu_elementwise_test \
         ./xpu_lora_upscale_sycl_kernels/xpu_lora_upscale_sycl_kernels_test \
         ./xpu_pipeline_integration/xpu_pipeline_integration_test \
         ./xpu_preprocess/xpu_preprocess_test \
         ./xpu_te_vae_stage_runtime/test_stage_runtime \
         ./xpu_vmm_staging_allocator/test_vmm_staging_allocator \
         ./xpu_xmx_kernels/xpu_xmx_kernels_test; do
  echo "##### $f" >> "$OUT"
  timeout 300 "$f" >> "$OUT" 2>&1
  echo "exit=$? for $f" >> "$OUT"
done
ctest --output-on-failure > "$P19/logs/ctest_p19.txt" 2>&1 || true
