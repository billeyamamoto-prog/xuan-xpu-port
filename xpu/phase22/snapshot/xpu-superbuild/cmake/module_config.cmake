# module_config.cmake — per-module build configuration for xpu-superbuild.
#
# Each entry: MODULE_<name>_DIR  (relative to xpu-superbuild/.., i.e. the
#             bot root where xpu-* live)
#             MODULE_<name>_HAS_CMAKE  (TRUE if the module has its own CMakeLists.txt)
#             MODULE_<name>_STD      (C++ standard: 17 or 20)
#             MODULE_<name>_BUILD    (host | sycl | python | host,syl ...)
#             MODULE_<name>_TEST     (host | sycl | python | orchestration | ...)
#             MODULE_<name>_NEEDS_B70, NEEDS_WEIGHTS, NEEDS_GOLD, NEEDS_FFMPEG
#             MODULE_<name>_ITEM, MODULE_<name>_DESC
#
# Paths are intentionally relative to the bot root (one level above
# xpu-superbuild/) so the superbuild is relocatable. No private paths/keys/
# personal data are embedded.

# ---------------------------------------------------------------------------
# Canonical shared sycl_compat.hpp (one definition, no ODR risk).
# ---------------------------------------------------------------------------
set(XPU_SUPERBUILD_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/common")

# ---------------------------------------------------------------------------
# Module list. Order matters: dependencies first (VMM before stage-runtime,
# stage-runtime before pipeline-integration).
#
# Format: set(MODULE_<name>_<key> <value>)
# ---------------------------------------------------------------------------

# --- item 17: video VAE encoder ---
set(MODULE_xpu_video_vae_encode_DIR         "xpu-video-vae-encode")
set(MODULE_xpu_video_vae_encode_HAS_CMAKE   TRUE)
set(MODULE_xpu_video_vae_encode_STD         17)
set(MODULE_xpu_video_vae_encode_BUILD       "host;sycl")
set(MODULE_xpu_video_vae_encode_TEST        "host;sycl")
set(MODULE_xpu_video_vae_encode_NEEDS_B70   TRUE)
set(MODULE_xpu_video_vae_encode_NEEDS_WEIGHTS TRUE)
set(MODULE_xpu_video_vae_encode_NEEDS_GOLD  TRUE)
set(MODULE_xpu_video_vae_encode_ITEM        17)
set(MODULE_xpu_video_vae_encode_DESC        "video VAE encoder (encode_video_f32 / encode_fcn3d_direct_f32)")

# --- item 23: Qwen3-VL text encoder ---
set(MODULE_xpu_qwen3vl_encoder_DIR          "xpu-qwen3vl-encoder")
set(MODULE_xpu_qwen3vl_encoder_HAS_CMAKE    TRUE)
set(MODULE_xpu_qwen3vl_encoder_STD          20)
set(MODULE_xpu_qwen3vl_encoder_BUILD        "host;sycl")
set(MODULE_xpu_qwen3vl_encoder_TEST         "host;sycl")
set(MODULE_xpu_qwen3vl_encoder_NEEDS_B70    TRUE)
set(MODULE_xpu_qwen3vl_encoder_NEEDS_WEIGHTS TRUE)
set(MODULE_xpu_qwen3vl_encoder_NEEDS_GOLD   TRUE)
set(MODULE_xpu_qwen3vl_encoder_ITEM         23)
set(MODULE_xpu_qwen3vl_encoder_DESC         "Qwen3-VL text encoder (stage/encode)")

# --- item 25: AddGuide/denoise mask/multi-ref ---
set(MODULE_xpu_addguide_multiref_DIR        "xpu-addguide-multiref")
set(MODULE_xpu_addguide_multiref_HAS_CMAKE  TRUE)
set(MODULE_xpu_addguide_multiref_STD        20)
set(MODULE_xpu_addguide_multiref_BUILD      "host;python")
set(MODULE_xpu_addguide_multiref_TEST       "host;python")
set(MODULE_xpu_addguide_multiref_NEEDS_B70  FALSE)
set(MODULE_xpu_addguide_multiref_NEEDS_WEIGHTS FALSE)
set(MODULE_xpu_addguide_multiref_NEEDS_GOLD TRUE)
set(MODULE_xpu_addguide_multiref_ITEM       25)
set(MODULE_xpu_addguide_multiref_DESC       "AddGuide / denoise mask / multi-reference input")

# --- item 26: Ref2VA bf16 attention ---
set(MODULE_xpu_bf16_attn_DIR                "xpu-bf16-attn")
set(MODULE_xpu_bf16_attn_HAS_CMAKE          TRUE)
set(MODULE_xpu_bf16_attn_STD                20)
set(MODULE_xpu_bf16_attn_BUILD              "host;sycl")
set(MODULE_xpu_bf16_attn_TEST               "host;sycl")
set(MODULE_xpu_bf16_attn_NEEDS_B70          TRUE)
set(MODULE_xpu_bf16_attn_NEEDS_WEIGHTS      FALSE)
set(MODULE_xpu_bf16_attn_NEEDS_GOLD         TRUE)
set(MODULE_xpu_bf16_attn_ITEM               26)
set(MODULE_xpu_bf16_attn_DESC               "Ref2VA bf16 attention")

# --- item 27: audio VAE + video VAE decoder ---
set(MODULE_xpu_av_vd_DIR                    "xpu-av-vd")
set(MODULE_xpu_av_vd_HAS_CMAKE              TRUE)
set(MODULE_xpu_av_vd_STD                    17)
set(MODULE_xpu_av_vd_BUILD                  "host;sycl")
set(MODULE_xpu_av_vd_TEST                   "host;sycl")
set(MODULE_xpu_av_vd_NEEDS_B70              TRUE)
set(MODULE_xpu_av_vd_NEEDS_WEIGHTS          TRUE)
set(MODULE_xpu_av_vd_NEEDS_GOLD             TRUE)
set(MODULE_xpu_av_vd_ITEM                   27)
set(MODULE_xpu_av_vd_DESC                   "audio VAE encode/decode + video VAE decoder")

# --- item 30: long-context two-pass ---
set(MODULE_xpu_longctx_DIR                  "xpu-longctx")
set(MODULE_xpu_longctx_HAS_CMAKE            TRUE)
set(MODULE_xpu_longctx_STD                  17)
set(MODULE_xpu_longctx_BUILD                "host;sycl")
set(MODULE_xpu_longctx_TEST                 "host;sycl")
set(MODULE_xpu_longctx_NEEDS_B70            TRUE)
set(MODULE_xpu_longctx_NEEDS_WEIGHTS        FALSE)
set(MODULE_xpu_longctx_NEEDS_GOLD           TRUE)
set(MODULE_xpu_longctx_ITEM                 30)
set(MODULE_xpu_longctx_DESC                 "S>=149k long context / two-pass acceleration")

# --- item 31: fusion kernels ---
set(MODULE_xpu_fusion_DIR                   "xpu-fusion")
set(MODULE_xpu_fusion_HAS_CMAKE             TRUE)
set(MODULE_xpu_fusion_STD                   20)   # phase 19: sources use std::bit_cast (C++20)
set(MODULE_xpu_fusion_BUILD                 "sycl")
set(MODULE_xpu_fusion_TEST                  "sycl")
set(MODULE_xpu_fusion_NEEDS_B70             TRUE)
set(MODULE_xpu_fusion_NEEDS_WEIGHTS         FALSE)
set(MODULE_xpu_fusion_NEEDS_GOLD            TRUE)
set(MODULE_xpu_fusion_ITEM                  31)
set(MODULE_xpu_fusion_DESC                  "fusion kernels / performance optimization")

# --- item 33: standalone pipeline skeleton ---
set(MODULE_xpu_pipeline_DIR                 "xpu-pipeline")
set(MODULE_xpu_pipeline_HAS_CMAKE           TRUE)
set(MODULE_xpu_pipeline_STD                 17)
set(MODULE_xpu_pipeline_BUILD               "host")
set(MODULE_xpu_pipeline_TEST                "host;orchestration")
set(MODULE_xpu_pipeline_NEEDS_B70           FALSE)
set(MODULE_xpu_pipeline_NEEDS_WEIGHTS       FALSE)
set(MODULE_xpu_pipeline_NEEDS_GOLD          FALSE)
set(MODULE_xpu_pipeline_ITEM                33)
set(MODULE_xpu_pipeline_DESC                "standalone pipeline integration design + skeleton")

# --- item 35: missing modules (tokenizer/sampler/mux/weight conversion) ---
set(MODULE_xpu_missing_modules_DIR          "xpu-missing-modules")
set(MODULE_xpu_missing_modules_HAS_CMAKE    TRUE)
set(MODULE_xpu_missing_modules_STD          20)
set(MODULE_xpu_missing_modules_BUILD        "host;python")
set(MODULE_xpu_missing_modules_TEST         "host;python")
set(MODULE_xpu_missing_modules_NEEDS_B70    FALSE)
set(MODULE_xpu_missing_modules_NEEDS_WEIGHTS FALSE)
set(MODULE_xpu_missing_modules_NEEDS_GOLD   FALSE)
set(MODULE_xpu_missing_modules_NEEDS_FFMPEG TRUE)
set(MODULE_xpu_missing_modules_ITEM         35)
set(MODULE_xpu_missing_modules_DESC         "tokenizer / sampler / muxer / weight conversion")

# --- item 37: LoRA/Turbo 4-step + Stage C latent upscale ---
set(MODULE_xpu_lora_upscale_DIR             "xpu-lora-upscale")
set(MODULE_xpu_lora_upscale_HAS_CMAKE       TRUE)
set(MODULE_xpu_lora_upscale_STD             20)   # phase 19: CMakeLists still sets 17; needs C++20
set(MODULE_xpu_lora_upscale_BUILD           "host;sycl")
set(MODULE_xpu_lora_upscale_TEST            "host;sycl")
set(MODULE_xpu_lora_upscale_NEEDS_B70       TRUE)
set(MODULE_xpu_lora_upscale_NEEDS_WEIGHTS   TRUE)
set(MODULE_xpu_lora_upscale_NEEDS_GOLD      TRUE)
set(MODULE_xpu_lora_upscale_ITEM            37)
set(MODULE_xpu_lora_upscale_DESC            "LoRA / Turbo 4-step + Stage C latent upscale")

# --- item 40: exact-bf16 conditioning ---
set(MODULE_xpu_conditioning_DIR             "xpu-conditioning")
set(MODULE_xpu_conditioning_HAS_CMAKE       TRUE)
set(MODULE_xpu_conditioning_STD             20)
set(MODULE_xpu_conditioning_BUILD           "host")
set(MODULE_xpu_conditioning_TEST            "host")
set(MODULE_xpu_conditioning_NEEDS_B70       FALSE)
set(MODULE_xpu_conditioning_NEEDS_WEIGHTS   FALSE)
set(MODULE_xpu_conditioning_NEEDS_GOLD      FALSE)
set(MODULE_xpu_conditioning_ITEM            40)
set(MODULE_xpu_conditioning_DESC            "exact-bf16 conditioning + GEMM rounding strategy")

# --- item 42: ref image/video/audio preprocessing ---
set(MODULE_xpu_preprocess_DIR               "xpu-preprocess")
set(MODULE_xpu_preprocess_HAS_CMAKE         TRUE)
set(MODULE_xpu_preprocess_STD               20)
set(MODULE_xpu_preprocess_BUILD             "host;python")
set(MODULE_xpu_preprocess_TEST              "host;python")
set(MODULE_xpu_preprocess_NEEDS_B70         FALSE)
set(MODULE_xpu_preprocess_NEEDS_WEIGHTS     FALSE)
set(MODULE_xpu_preprocess_NEEDS_GOLD        FALSE)
set(MODULE_xpu_preprocess_ITEM              42)
set(MODULE_xpu_preprocess_DESC              "ref image/video/audio preprocessing + prompt tag/vision packaging")

# --- item 44: exact-bf16 elementwise ---
set(MODULE_xpu_elementwise_DIR              "xpu-elementwise")
set(MODULE_xpu_elementwise_HAS_CMAKE        TRUE)
set(MODULE_xpu_elementwise_STD              20)
set(MODULE_xpu_elementwise_BUILD            "host")
set(MODULE_xpu_elementwise_TEST             "host")
set(MODULE_xpu_elementwise_NEEDS_B70        FALSE)
set(MODULE_xpu_elementwise_NEEDS_WEIGHTS    FALSE)
set(MODULE_xpu_elementwise_NEEDS_GOLD       FALSE)
set(MODULE_xpu_elementwise_ITEM             44)
set(MODULE_xpu_elementwise_DESC             "exact-bf16 elementwise + bit-exact GEMM accumulation")

# --- item 46: host-side pipeline integration + test ---
set(MODULE_xpu_pipeline_integration_DIR     "xpu-pipeline-integration")
set(MODULE_xpu_pipeline_integration_HAS_CMAKE TRUE)
set(MODULE_xpu_pipeline_integration_STD     20)
set(MODULE_xpu_pipeline_integration_BUILD   "host;python")
set(MODULE_xpu_pipeline_integration_TEST    "host;python;orchestration")
set(MODULE_xpu_pipeline_integration_NEEDS_B70 FALSE)
set(MODULE_xpu_pipeline_integration_NEEDS_WEIGHTS FALSE)
set(MODULE_xpu_pipeline_integration_NEEDS_GOLD FALSE)
set(MODULE_xpu_pipeline_integration_NEEDS_FFMPEG TRUE)
set(MODULE_xpu_pipeline_integration_ITEM    46)
set(MODULE_xpu_pipeline_integration_DESC    "host-side standalone pipeline integration + test")

# --- item 48: unified build/validation harness ---
set(MODULE_xpu_validation_harness_DIR       "xpu-validation-harness")
set(MODULE_xpu_validation_harness_HAS_CMAKE FALSE)
set(MODULE_xpu_validation_harness_STD       20)
set(MODULE_xpu_validation_harness_BUILD     "python")
set(MODULE_xpu_validation_harness_TEST      "python")
set(MODULE_xpu_validation_harness_NEEDS_B70 FALSE)
set(MODULE_xpu_validation_harness_NEEDS_WEIGHTS FALSE)
set(MODULE_xpu_validation_harness_NEEDS_GOLD FALSE)
set(MODULE_xpu_validation_harness_ITEM      48)
set(MODULE_xpu_validation_harness_DESC      "unified build/validation harness + parity test scripts")

# --- item 50: XMX/oneDNN fast kernels ---
set(MODULE_xpu_xmx_kernels_DIR              "xpu-xmx-kernels")
set(MODULE_xpu_xmx_kernels_HAS_CMAKE        TRUE)
set(MODULE_xpu_xmx_kernels_STD              20)
set(MODULE_xpu_xmx_kernels_BUILD            "host;sycl")
set(MODULE_xpu_xmx_kernels_TEST             "host;sycl")
set(MODULE_xpu_xmx_kernels_NEEDS_B70        TRUE)
set(MODULE_xpu_xmx_kernels_NEEDS_WEIGHTS    FALSE)
set(MODULE_xpu_xmx_kernels_NEEDS_GOLD       FALSE)
set(MODULE_xpu_xmx_kernels_ITEM             50)
set(MODULE_xpu_xmx_kernels_DESC             "XMX/oneDNN fast kernels for TE/VAE/attention perf")

# --- item 52: LoRA/upscale SYCL device kernels ---
set(MODULE_xpu_lora_upscale_sycl_kernels_DIR "xpu-lora-upscale-sycl-kernels")
set(MODULE_xpu_lora_upscale_sycl_kernels_HAS_CMAKE TRUE)
set(MODULE_xpu_lora_upscale_sycl_kernels_STD 20)
set(MODULE_xpu_lora_upscale_sycl_kernels_BUILD "host;sycl")
set(MODULE_xpu_lora_upscale_sycl_kernels_TEST "host;sycl")
set(MODULE_xpu_lora_upscale_sycl_kernels_NEEDS_B70 TRUE)
set(MODULE_xpu_lora_upscale_sycl_kernels_NEEDS_WEIGHTS FALSE)
set(MODULE_xpu_lora_upscale_sycl_kernels_NEEDS_GOLD FALSE)
set(MODULE_xpu_lora_upscale_sycl_kernels_ITEM 52)
set(MODULE_xpu_lora_upscale_sycl_kernels_DESC "LoRA fold + Stage C SYCL device kernels")

# --- item 54: conditioning + elementwise SYCL device kernels ---
set(MODULE_xpu_conditioning_elementwise_sycl_kernels_DIR "xpu-conditioning-elementwise-sycl-kernels")
set(MODULE_xpu_conditioning_elementwise_sycl_kernels_HAS_CMAKE TRUE)
set(MODULE_xpu_conditioning_elementwise_sycl_kernels_STD 20)
set(MODULE_xpu_conditioning_elementwise_sycl_kernels_BUILD "host;sycl")
set(MODULE_xpu_conditioning_elementwise_sycl_kernels_TEST "host;sycl")
set(MODULE_xpu_conditioning_elementwise_sycl_kernels_NEEDS_B70 TRUE)
set(MODULE_xpu_conditioning_elementwise_sycl_kernels_NEEDS_WEIGHTS FALSE)
set(MODULE_xpu_conditioning_elementwise_sycl_kernels_NEEDS_GOLD FALSE)
set(MODULE_xpu_conditioning_elementwise_sycl_kernels_ITEM 54)
set(MODULE_xpu_conditioning_elementwise_sycl_kernels_DESC "conditioning + elementwise SYCL device kernels")

# --- item 56: AddGuide/denoise mask/reinject SYCL kernels ---
set(MODULE_xpu_addguide_reinject_sycl_kernels_DIR "xpu-addguide-reinject-sycl-kernels")
set(MODULE_xpu_addguide_reinject_sycl_kernels_HAS_CMAKE TRUE)
set(MODULE_xpu_addguide_reinject_sycl_kernels_STD 20)
set(MODULE_xpu_addguide_reinject_sycl_kernels_BUILD "host;sycl")
set(MODULE_xpu_addguide_reinject_sycl_kernels_TEST "host;sycl")
set(MODULE_xpu_addguide_reinject_sycl_kernels_NEEDS_B70 TRUE)
set(MODULE_xpu_addguide_reinject_sycl_kernels_NEEDS_WEIGHTS FALSE)
set(MODULE_xpu_addguide_reinject_sycl_kernels_NEEDS_GOLD FALSE)
set(MODULE_xpu_addguide_reinject_sycl_kernels_ITEM 56)
set(MODULE_xpu_addguide_reinject_sycl_kernels_DESC "AddGuide/denoise mask/reinject SYCL kernels")

# --- item 58: ControlNet / control hint support ---
set(MODULE_xpu_controlnet_DIR               "xpu-controlnet")
set(MODULE_xpu_controlnet_HAS_CMAKE         TRUE)
set(MODULE_xpu_controlnet_STD               20)
set(MODULE_xpu_controlnet_BUILD             "host;python")
set(MODULE_xpu_controlnet_TEST              "host;python")
set(MODULE_xpu_controlnet_NEEDS_B70         FALSE)
set(MODULE_xpu_controlnet_NEEDS_WEIGHTS     FALSE)
set(MODULE_xpu_controlnet_NEEDS_GOLD        TRUE)
set(MODULE_xpu_controlnet_ITEM              58)
set(MODULE_xpu_controlnet_DESC              "ControlNet / control hint support design + host prototype")

# --- item 60: TE/VAE stage() host runtime ---
set(MODULE_xpu_te_vae_stage_runtime_DIR     "xpu-te-vae-stage-runtime")
set(MODULE_xpu_te_vae_stage_runtime_HAS_CMAKE TRUE)
set(MODULE_xpu_te_vae_stage_runtime_STD     20)
set(MODULE_xpu_te_vae_stage_runtime_BUILD   "host")
set(MODULE_xpu_te_vae_stage_runtime_TEST    "host")
set(MODULE_xpu_te_vae_stage_runtime_NEEDS_B70 FALSE)
set(MODULE_xpu_te_vae_stage_runtime_NEEDS_WEIGHTS FALSE)
set(MODULE_xpu_te_vae_stage_runtime_NEEDS_GOLD FALSE)
set(MODULE_xpu_te_vae_stage_runtime_ITEM    60)
set(MODULE_xpu_te_vae_stage_runtime_DESC    "TE / VAE stage() host runtime (sub-allocator + pinned staging)")

# --- new: VMM / SVM memory arena + pinned staging allocator ---
set(MODULE_xpu_vmm_staging_allocator_DIR    "xpu-vmm-staging-allocator")
set(MODULE_xpu_vmm_staging_allocator_HAS_CMAKE TRUE)
set(MODULE_xpu_vmm_staging_allocator_STD    20)
set(MODULE_xpu_vmm_staging_allocator_BUILD  "host")
set(MODULE_xpu_vmm_staging_allocator_TEST   "host")
set(MODULE_xpu_vmm_staging_allocator_NEEDS_B70 FALSE)
set(MODULE_xpu_vmm_staging_allocator_NEEDS_WEIGHTS FALSE)
set(MODULE_xpu_vmm_staging_allocator_NEEDS_GOLD FALSE)
set(MODULE_xpu_vmm_staging_allocator_ITEM   "new")
set(MODULE_xpu_vmm_staging_allocator_DESC   "VMM / SVM memory arena + pinned staging allocator")

# --- new: ComfyUI gold probe / parity scripts (Python) ---
set(MODULE_xpu_comfyui_gold_probe_DIR       "xpu-comfyui-gold-probe")
set(MODULE_xpu_comfyui_gold_probe_HAS_CMAKE FALSE)
set(MODULE_xpu_comfyui_gold_probe_STD       20)
set(MODULE_xpu_comfyui_gold_probe_BUILD     "python")
set(MODULE_xpu_comfyui_gold_probe_TEST      "python")
set(MODULE_xpu_comfyui_gold_probe_NEEDS_B70 FALSE)
set(MODULE_xpu_comfyui_gold_probe_NEEDS_WEIGHTS TRUE)
set(MODULE_xpu_comfyui_gold_probe_NEEDS_GOLD TRUE)
set(MODULE_xpu_comfyui_gold_probe_ITEM      "new")
set(MODULE_xpu_comfyui_gold_probe_DESC      "ComfyUI MiniMax-H3 gold probe / parity scripts")

# --- new: standalone CLI / end-to-end runner ---
set(MODULE_xpu_cli_runner_DIR              "xpu-cli-runner")
set(MODULE_xpu_cli_runner_HAS_CMAKE        TRUE)
set(MODULE_xpu_cli_runner_STD              20)
set(MODULE_xpu_cli_runner_BUILD            "host")
set(MODULE_xpu_cli_runner_TEST             "host")
set(MODULE_xpu_cli_runner_NEEDS_B70        FALSE)
set(MODULE_xpu_cli_runner_NEEDS_WEIGHTS    FALSE)
set(MODULE_xpu_cli_runner_NEEDS_GOLD       FALSE)
set(MODULE_xpu_cli_runner_NEEDS_FFMPEG     TRUE)
set(MODULE_xpu_cli_runner_ITEM             "new")
set(MODULE_xpu_cli_runner_DESC             "standalone CLI / end-to-end runner for xuan-XPU pipeline")

# --- new: MiniMaxAudioVAE DAC encoder (standalone, companion to xpu-av-vd decode) ---
set(MODULE_xpu_audio_vae_encode_DIR        "xpu-audio-vae-encode")
set(MODULE_xpu_audio_vae_encode_HAS_CMAKE  TRUE)
set(MODULE_xpu_audio_vae_encode_STD        20)
set(MODULE_xpu_audio_vae_encode_BUILD      "host;sycl")
set(MODULE_xpu_audio_vae_encode_TEST       "host")
set(MODULE_xpu_audio_vae_encode_NEEDS_B70  TRUE)
set(MODULE_xpu_audio_vae_encode_NEEDS_WEIGHTS TRUE)
set(MODULE_xpu_audio_vae_encode_NEEDS_GOLD TRUE)
set(MODULE_xpu_audio_vae_encode_ITEM       "new")
set(MODULE_xpu_audio_vae_encode_DESC       "MiniMaxAudioVAE DAC encoder (conv1d/AMPBlock/RVQ/AttnProjection) with bounded workspace")

# --- new: DiT grounding / cross-attention (Q from DiT hidden, K/V from VAE encode ref latent) ---
set(MODULE_xpu_cross_attn_grounding_DIR        "xpu-cross-attn-grounding")
set(MODULE_xpu_cross_attn_grounding_HAS_CMAKE  TRUE)
set(MODULE_xpu_cross_attn_grounding_STD        20)
set(MODULE_xpu_cross_attn_grounding_BUILD      "host;sycl")
set(MODULE_xpu_cross_attn_grounding_TEST       "host")
set(MODULE_xpu_cross_attn_grounding_NEEDS_B70  TRUE)
set(MODULE_xpu_cross_attn_grounding_NEEDS_WEIGHTS FALSE)
set(MODULE_xpu_cross_attn_grounding_NEEDS_GOLD TRUE)
set(MODULE_xpu_cross_attn_grounding_ITEM       "new")
set(MODULE_xpu_cross_attn_grounding_DESC       "DiT grounding / cross-attention (Q from DiT hidden, K/V from VAE encode ref latent, KV sharing with self-attn)")

# --- item 19: Spark/Sol sparse attention ---
set(MODULE_xpu_sparse_attn_DIR              "xpu-sparse-attn")
set(MODULE_xpu_sparse_attn_HAS_CMAKE        TRUE)
set(MODULE_xpu_sparse_attn_STD              20)
set(MODULE_xpu_sparse_attn_BUILD            "host;sycl")
set(MODULE_xpu_sparse_attn_TEST             "host;sycl")
set(MODULE_xpu_sparse_attn_NEEDS_B70        TRUE)
set(MODULE_xpu_sparse_attn_NEEDS_WEIGHTS    FALSE)
set(MODULE_xpu_sparse_attn_NEEDS_GOLD       TRUE)
set(MODULE_xpu_sparse_attn_ITEM             19)
set(MODULE_xpu_sparse_attn_DESC             "Spark/Sol sparse attention")

# --- item 91 (phase 22): VAE performance fast paths (oneDNN/XMX) ---
# Delivered by NIMNIM: xpu-vae-perf-opt (conv3d/conv1d/convT1d/linear/attention/
# swiglu/rvq/attn_projection oneDNN + helper kernels; all fast paths fail-soft
# to the caller's scalar kernels). Phase 22 integrates it into the superbuild;
# host build compiles with the fast paths disabled, the SYCL target uses
# oneDNN 2026.1 (XPU_USE_ONEDNN / XPU_USE_XMX_KERNELS gates inside the module).
set(MODULE_xpu_vae_perf_opt_DIR              "xpu-vae-perf-opt")
set(MODULE_xpu_vae_perf_opt_HAS_CMAKE        TRUE)
set(MODULE_xpu_vae_perf_opt_STD              20)
set(MODULE_xpu_vae_perf_opt_BUILD            "host;sycl")
set(MODULE_xpu_vae_perf_opt_TEST             "host;sycl")
set(MODULE_xpu_vae_perf_opt_NEEDS_B70        TRUE)
set(MODULE_xpu_vae_perf_opt_NEEDS_WEIGHTS    FALSE)
set(MODULE_xpu_vae_perf_opt_NEEDS_GOLD       FALSE)
set(MODULE_xpu_vae_perf_opt_ITEM             "new")
set(MODULE_xpu_vae_perf_opt_DESC             "VAE perf fast paths: oneDNN conv3d/conv1d/convT1d/linear/attention + SwiGLU/RVQ/AttnProjection helper kernels")



# ---------------------------------------------------------------------------
# phase 19 (item 87): superbuild completion — genex + cmake_shim
#
# * The per-module CMakeLists of xpu-fusion and xpu-lora-upscale (and the three
#   modules fixed in phase 18: xpu-av-vd, xpu-longctx, xpu-video-vae-encode) now
#   carry $<$<CXX_COMPILER_ID:Intel,IntelLLVM>:-fsycl> so icpx -fsycl is really
#   used (CXX_COMPILER_ID is IntelLLVM, not Intel).  xpu-fusion and
#   xpu-lora-upscale are therefore real SYCL targets in the b70 preset; both
#   compile+link as part of the 59-target set.
# * cmake_shim/ (FindSYCL.cmake -> SYCL::sycl; dnnl/dnnl-config.cmake ->
#   dnnl::dnnl alias over oneDNN 2026.1's DNNL::dnnl) lives in the snapshot and
#   can be picked up automatically: if the snapshot has a cmake_shim/ sibling
#   and the caller sets XPU_USE_CMAKE_SHIM=ON (default ON for the b70 preset),
#   the superbuild prepends it to CMAKE_MODULE_PATH/CMAKE_PREFIX_PATH.
#   See xpu-superbuild/cmake_shim/README.md for the exact contents and the
#   repository copy command (bin/phase19_setup_shim.sh).
# ---------------------------------------------------------------------------
option(XPU_USE_CMAKE_SHIM "phase 19: auto-use cmake_shim/ for SYCL/oneDNN targets" ON)
set(XPU_SYCL_CMAKE_SHIM_DIR "${CMAKE_SOURCE_DIR}/cmake_shim" CACHE PATH
    "phase 19: directory holding FindSYCL.cmake + dnnl/ shim (empty = off)")
if(XPU_USE_CMAKE_SHIM AND EXISTS "${XPU_SYCL_CMAKE_SHIM_DIR}/FindSYCL.cmake")
    list(PREPEND CMAKE_MODULE_PATH "${XPU_SYCL_CMAKE_SHIM_DIR}")
    list(PREPEND CMAKE_PREFIX_PATH "${XPU_SYCL_CMAKE_SHIM_DIR}")
    set(SYCL_CMAKE_SHIM_ACTIVE TRUE)
    message(STATUS "xpu-superbuild: phase 19 cmake_shim active: ${XPU_SYCL_CMAKE_SHIM_DIR}")
endif()

# phase 19: XMX fast path default ON when the sibling xpu-xmx-kernels tree is
# present; the module CMakeLists only compile the fast path when both
# XPU_USE_XMX_KERNELS and XMX_KERNELS_DIR are set.
option(XPU_USE_XMX_KERNELS "Enable XMX/oneDNN fast-path integration (B70)" ON)
get_filename_component(_xpu_xmx_dir "${CMAKE_SOURCE_DIR}/../xpu-xmx-kernels" ABSOLUTE)
if(XPU_USE_XMX_KERNELS AND EXISTS "${_xpu_xmx_dir}/include/xmx_kernels.hpp")
    set(XMX_KERNELS_DIR "${_xpu_xmx_dir}" CACHE STRING
        "phase 19: xpu-xmx-kernels source dir for XPU_USE_XMX_KERNELS" FORCE)
endif()

# Ordered list of module names (dependency-aware: VMM, stage-runtime first).
set(XPU_SUPERBUILD_MODULES
    xpu_vmm_staging_allocator
    xpu_te_vae_stage_runtime
    xpu_video_vae_encode
    xpu_av_vd
    xpu_qwen3vl_encoder
    xpu_addguide_multiref
    xpu_bf16_attn
    xpu_longctx
    xpu_fusion
    xpu_pipeline
    xpu_missing_modules
    xpu_lora_upscale
    xpu_conditioning
    xpu_preprocess
    xpu_elementwise
    xpu_pipeline_integration
    xpu_cli_runner
    xpu_audio_vae_encode
    xpu_cross_attn_grounding
    xpu_xmx_kernels
    xpu_lora_upscale_sycl_kernels
    xpu_conditioning_elementwise_sycl_kernels
    xpu_addguide_reinject_sycl_kernels
    xpu_controlnet
    xpu_validation_harness
    xpu_comfyui_gold_probe
    xpu_sparse_attn
    xpu_vae_perf_opt
)

# Helper: resolve a module dir to an absolute path.
function(xpu_superbuild_module_dir name out_var)
    set(dir_var MODULE_${name}_DIR)
    if (NOT DEFINED ${dir_var})
        message(FATAL_ERROR "xpu_superbuild_module_dir: unknown module '${name}'")
    endif()
    # NOTE: CMake 3.28 get_filename_component(.. ABSOLUTE BASE_DIR <base with ..>)
    # does not collapse the trailing .. in BASE_DIR before resolving the
    # relative path. Normalize the bot root first (phase 16 fix).
    get_filename_component(_bot_root "${CMAKE_SOURCE_DIR}/.." ABSOLUTE)
    get_filename_component(abs_dir "${${dir_var}}" ABSOLUTE BASE_DIR "${_bot_root}")
    set(${out_var} "${abs_dir}" PARENT_SCOPE)
endfunction()
