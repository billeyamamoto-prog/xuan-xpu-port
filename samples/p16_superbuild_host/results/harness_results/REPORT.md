# xuan-XPU Unified Build / Validation Harness Report
Generated: 2026-12-23T05:08:53.459052+00:00
Root: /tmp/xuan-xpu-p16
Total time: 21.402 s

## Summary
- Total modules: 28
- PASS: 1 | FAIL: 15 | SKIP: 12 | ERROR: 0

## Capabilities
- compiler_host: /usr/bin/g++
- compiler_sycl: None
- cmake: /usr/bin/cmake
- python3: /usr/bin/python3
- ffmpeg: /usr/bin/ffmpeg
- b70: False
- sycl_toolchain: False

## Per-module results
| module | item | build | test | status | detail | build_s | test_s | log |
|---|---|---|---|---|---|---|---|---|
| xpu-addguide-multiref | 25 | None | None | SKIP | no ComfyUI/torch gold dir (XPU_HARNESS_GOLD) | 0.0 | 0.0 |  |
| xpu-addguide-reinject-sycl-kernels | None | FAIL | FAIL | FAIL | cmake build failed (rc=2) | build: FAIL | 0.247 | 0.238 | /tmp/xuan-xpu-p16/harness_results/xpu-addguide-reinject-sycl-kernels/test_host.log |
| xpu-audio-vae-encode | None | FAIL | FAIL | FAIL | cmake build failed (rc=2) | build: FAIL | 0.206 | 0.036 | /tmp/xuan-xpu-p16/harness_results/xpu-audio-vae-encode/test_host.log |
| xpu-av-vd | 27 | None | None | SKIP | no SYCL compiler (icpx/dpcpp); no Arc B70 device detected; no public weights dir (XPU_HARNESS_WEIGHTS); no ComfyUI/torch gold dir (XPU_HARNESS_GOLD) | 0.0 | 0.0 |  |
| xpu-bf16-attn | 26 | None | None | SKIP | no SYCL compiler (icpx/dpcpp); no Arc B70 device detected; no ComfyUI/torch gold dir (XPU_HARNESS_GOLD) | 0.0 | 0.0 |  |
| xpu-cli-runner | None | FAIL | FAIL | FAIL | cmake build failed (rc=2) | build: FAIL | 2.184 | 0.014 | /tmp/xuan-xpu-p16/harness_results/xpu-cli-runner/test_host.log |
| xpu-comfyui-gold-probe | None | PASS | SKIP | SKIP | cmake host build ok | 0.069 | 0.0 | /tmp/xuan-xpu-p16/harness_results/xpu-comfyui-gold-probe/build_host.log |
| xpu-conditioning | 40 | FAIL | SKIP | FAIL | cmake build failed (rc=2) | build: FAIL | 0.587 | 0.0 | /tmp/xuan-xpu-p16/harness_results/xpu-conditioning/build_host.log |
| xpu-conditioning-elementwise-sycl-kernels | None | FAIL | FAIL | FAIL | cmake build failed (rc=2) | build: FAIL | 0.427 | 0.252 | /tmp/xuan-xpu-p16/harness_results/xpu-conditioning-elementwise-sycl-kernels/test_host.log |
| xpu-controlnet | None | FAIL | FAIL | FAIL | cmake build failed (rc=2) | build: FAIL | 0.452 | 0.518 | /tmp/xuan-xpu-p16/harness_results/xpu-controlnet/test_host.log |
| xpu-cross-attn-grounding | None | FAIL | FAIL | FAIL | cmake build failed (rc=2) | build: FAIL | 0.232 | 0.029 | /tmp/xuan-xpu-p16/harness_results/xpu-cross-attn-grounding/test_host.log |
| xpu-elementwise | 44 | FAIL | FAIL | FAIL | cmake build failed (rc=2) | build: FAIL | 0.418 | 0.446 | /tmp/xuan-xpu-p16/harness_results/xpu-elementwise/test_host.log |
| xpu-fusion | 31 | None | None | SKIP | no SYCL compiler (icpx/dpcpp); no Arc B70 device detected; no ComfyUI/torch gold dir (XPU_HARNESS_GOLD) | 0.0 | 0.0 |  |
| xpu-longctx | 30 | None | None | SKIP | no SYCL compiler (icpx/dpcpp); no Arc B70 device detected; no ComfyUI/torch gold dir (XPU_HARNESS_GOLD) | 0.0 | 0.0 |  |
| xpu-lora-upscale | 37 | None | None | SKIP | no SYCL compiler (icpx/dpcpp); no Arc B70 device detected; no public weights dir (XPU_HARNESS_WEIGHTS); no ComfyUI/torch gold dir (XPU_HARNESS_GOLD) | 0.0 | 0.0 |  |
| xpu-lora-upscale-sycl-kernels | None | FAIL | FAIL | FAIL | cmake build failed (rc=2) | build: FAIL | 0.416 | 0.257 | /tmp/xuan-xpu-p16/harness_results/xpu-lora-upscale-sycl-kernels/test_host.log |
| xpu-missing-modules | 35 | PASS | SKIP | SKIP | cmake host build ok | 3.137 | 0.0 | /tmp/xuan-xpu-p16/harness_results/xpu-missing-modules/build_host.log |
| xpu-pipeline | 33 | FAIL | SKIP | FAIL | cmake build failed (rc=2) | build: FAIL | 0.716 | 0.0 | /tmp/xuan-xpu-p16/harness_results/xpu-pipeline/build_host.log |
| xpu-pipeline-integration | 46 | FAIL | FAIL | FAIL | cmake build failed (rc=2) | build: FAIL | 1.588 | 0.019 | /tmp/xuan-xpu-p16/harness_results/xpu-pipeline-integration/test_host.log |
| xpu-preprocess | 42 | PASS | SKIP | SKIP | cmake host build ok | 1.689 | 0.0 | /tmp/xuan-xpu-p16/harness_results/xpu-preprocess/build_host.log |
| xpu-qwen3vl-encoder | 23 | None | None | SKIP | no SYCL compiler (icpx/dpcpp); no Arc B70 device detected; no public weights dir (XPU_HARNESS_WEIGHTS); no ComfyUI/torch gold dir (XPU_HARNESS_GOLD) | 0.0 | 0.0 |  |
| xpu-sparse-attn | None | FAIL | SKIP | FAIL | cmake build failed (rc=2) | build: FAIL | 0.237 | 0.0 | /tmp/xuan-xpu-p16/harness_results/xpu-sparse-attn/build_host.log |
| xpu-superbuild | None | FAIL | SKIP | FAIL | cmake build failed (rc=2) | build: FAIL | 2.493 | 0.0 | /tmp/xuan-xpu-p16/harness_results/xpu-superbuild/build_host.log |
| xpu-te-vae-stage-runtime | None | FAIL | FAIL | FAIL | cmake build failed (rc=2) | build: FAIL | 0.313 | 0.479 | /tmp/xuan-xpu-p16/harness_results/xpu-te-vae-stage-runtime/test_host.log |
| xpu-validation-harness | None | SKIP | SKIP | SKIP | build kind 'host' not automatable (see BUILD.md) | 0.0 | 0.0 |  |
| xpu-video-vae-encode | 17 | None | None | SKIP | no SYCL compiler (icpx/dpcpp); no Arc B70 device detected; no public weights dir (XPU_HARNESS_WEIGHTS); no ComfyUI/torch gold dir (XPU_HARNESS_GOLD) | 0.0 | 0.0 |  |
| xpu-vmm-staging-allocator | None | PASS | PASS | PASS | cmake host build ok | 1.239 | 0.876 | /tmp/xuan-xpu-p16/harness_results/xpu-vmm-staging-allocator/test_host.log |
| xpu-xmx-kernels | None | PASS | FAIL | FAIL | host test compile failed (rc=1) | 1.134 | 0.439 | /tmp/xuan-xpu-p16/harness_results/xpu-xmx-kernels/test_host.log |

## Failed / errored modules
- xpu-addguide-reinject-sycl-kernels: cmake build failed (rc=2) | build: FAIL (log: /tmp/xuan-xpu-p16/harness_results/xpu-addguide-reinject-sycl-kernels/test_host.log)
- xpu-audio-vae-encode: cmake build failed (rc=2) | build: FAIL (log: /tmp/xuan-xpu-p16/harness_results/xpu-audio-vae-encode/test_host.log)
- xpu-cli-runner: cmake build failed (rc=2) | build: FAIL (log: /tmp/xuan-xpu-p16/harness_results/xpu-cli-runner/test_host.log)
- xpu-conditioning: cmake build failed (rc=2) | build: FAIL (log: /tmp/xuan-xpu-p16/harness_results/xpu-conditioning/build_host.log)
- xpu-conditioning-elementwise-sycl-kernels: cmake build failed (rc=2) | build: FAIL (log: /tmp/xuan-xpu-p16/harness_results/xpu-conditioning-elementwise-sycl-kernels/test_host.log)
- xpu-controlnet: cmake build failed (rc=2) | build: FAIL (log: /tmp/xuan-xpu-p16/harness_results/xpu-controlnet/test_host.log)
- xpu-cross-attn-grounding: cmake build failed (rc=2) | build: FAIL (log: /tmp/xuan-xpu-p16/harness_results/xpu-cross-attn-grounding/test_host.log)
- xpu-elementwise: cmake build failed (rc=2) | build: FAIL (log: /tmp/xuan-xpu-p16/harness_results/xpu-elementwise/test_host.log)
- xpu-lora-upscale-sycl-kernels: cmake build failed (rc=2) | build: FAIL (log: /tmp/xuan-xpu-p16/harness_results/xpu-lora-upscale-sycl-kernels/test_host.log)
- xpu-pipeline: cmake build failed (rc=2) | build: FAIL (log: /tmp/xuan-xpu-p16/harness_results/xpu-pipeline/build_host.log)
- xpu-pipeline-integration: cmake build failed (rc=2) | build: FAIL (log: /tmp/xuan-xpu-p16/harness_results/xpu-pipeline-integration/test_host.log)
- xpu-sparse-attn: cmake build failed (rc=2) | build: FAIL (log: /tmp/xuan-xpu-p16/harness_results/xpu-sparse-attn/build_host.log)
- xpu-superbuild: cmake build failed (rc=2) | build: FAIL (log: /tmp/xuan-xpu-p16/harness_results/xpu-superbuild/build_host.log)
- xpu-te-vae-stage-runtime: cmake build failed (rc=2) | build: FAIL (log: /tmp/xuan-xpu-p16/harness_results/xpu-te-vae-stage-runtime/test_host.log)
- xpu-xmx-kernels: host test compile failed (rc=1) (log: /tmp/xuan-xpu-p16/harness_results/xpu-xmx-kernels/test_host.log)

## Notes
- SKIP means the module/test could not run (no compiler, no B70, no 
  weights, no gold, or no ffmpeg); it is not a failure.
- SYCL device tests are declared but skipped unless Arc B70 + icpx 
  are present; run them on the B70 target environment.
- All paths (weights, gold, results) are configurable via CLI flags 
  or env vars; no private paths are embedded.
