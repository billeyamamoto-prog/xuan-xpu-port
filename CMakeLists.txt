cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED ROCM_PATH OR "${ROCM_PATH}" STREQUAL "")
    if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
        set(ROCM_PATH "$ENV{ROCM_PATH}")
    else()
        set(ROCM_PATH "/opt/rocm")
    endif()
endif()

if(NOT DEFINED CMAKE_CXX_COMPILER)
    if(EXISTS "${ROCM_PATH}/llvm/bin/clang++")
        set(CMAKE_CXX_COMPILER "${ROCM_PATH}/llvm/bin/clang++")
    elseif(EXISTS "/usr/lib/llvm-21/bin/clang++")
        set(CMAKE_CXX_COMPILER "/usr/lib/llvm-21/bin/clang++")
    endif()
endif()

project(r9700_h3_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(R9700_ENABLE_LTO "Enable global LTO (release integration only)" OFF)

find_program(HIPCC_EXECUTABLE NAMES hipcc HINTS "${ROCM_PATH}/bin" PATHS /usr/bin NO_DEFAULT_PATH)
if(NOT HIPCC_EXECUTABLE)
    find_program(HIPCC_EXECUTABLE NAMES hipcc REQUIRED)
endif()
find_program(LLVM_OBJDUMP_EXECUTABLE NAMES llvm-objdump HINTS "${ROCM_PATH}/llvm/bin" /usr/lib/llvm-21/bin PATHS /usr/bin REQUIRED)

find_library(R9700_AMDHIP64_LIB NAMES amdhip64 HINTS "${ROCM_PATH}/lib" "${ROCM_PATH}/lib64" NO_DEFAULT_PATH)
if(NOT R9700_AMDHIP64_LIB)
    find_library(R9700_AMDHIP64_LIB NAMES amdhip64 REQUIRED)
endif()
get_filename_component(R9700_ROCM_LIB_DIR "${R9700_AMDHIP64_LIB}" DIRECTORY)

find_library(R9700_HIPBLASLT_LIB NAMES hipblaslt HINTS "${ROCM_PATH}/lib" "${ROCM_PATH}/lib64" NO_DEFAULT_PATH)
if(NOT R9700_HIPBLASLT_LIB)
    find_library(R9700_HIPBLASLT_LIB NAMES hipblaslt)
endif()

set(R9700_HIP_FLAGS
    --offload-arch=gfx1201
    -O3
    -mno-wavefrontsize64
    -std=c++20
    -Wall
    -Wextra
    -Wno-unused-parameter
)
set(R9700_CXX_LTO_COMPILE_FLAGS "")
set(R9700_CXX_LTO_LINK_FLAGS "")
if(R9700_ENABLE_LTO)
    list(APPEND R9700_HIP_FLAGS -flto)
    list(APPEND R9700_CXX_LTO_COMPILE_FLAGS -flto)
    list(APPEND R9700_CXX_LTO_LINK_FLAGS -flto -fuse-ld=lld)
endif()

# Scope -ffp-contract=off strictly to specific parity reference TUs
set_source_files_properties(
    src/models/h3/h3_modules.hip
    src/codecs/qwen3vl/qwen3vl_cpu_ref.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
)

# Runtime base library (CPU + HIP runtime API, model-agnostic)
add_library(r9700_runtime STATIC
    src/runtime/safetensors.cpp
    src/runtime/safetensors_writer.cpp
    src/runtime/arena.cpp
    src/runtime/vmm_pool.cpp
)
target_include_directories(r9700_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    "${ROCM_PATH}/include"
)
target_compile_options(r9700_runtime PRIVATE
    -O3 -Wall -Wextra -Wno-unused-parameter -D__HIP_PLATFORM_AMD__
    ${R9700_CXX_LTO_COMPILE_FLAGS}
)
target_link_libraries(r9700_runtime PUBLIC ${R9700_AMDHIP64_LIB})

# Tier 1 pure-CPU parity library
add_library(r9700_tier1_parity STATIC
    src/codecs/audio_vae/audio_vae_encoder_cpu.cpp
    src/codecs/video_vae/video_vae_multiframe_encoder.cpp
    src/codecs/video_vae/ref_media_io.cpp
    src/codecs/qwen3vl/qwen_bpe_tokenizer.cpp
    src/models/h3/h3_cond_builder.cpp
    src/models/h3/h3_cond_assembler.cpp
    src/models/h3/h3_cond_io.cpp
    src/models/h3/h3_sampler.cpp
    src/models/h3/h3_full_modes_plan.cpp
    src/models/h3/h3_full_modes_probe.cpp
    src/models/h3/h3_mode_runtime.cpp
    src/app/h3_twopass_handoff.cpp
    src/app/h3_release_manifest.cpp
    src/app/h3_parity_cli_args.cpp
    src/app/h3_twopass_orchestrator.cpp
    src/app/h3_tier1_parity_bridge.cpp
    src/app/h3_server_parity_api.cpp
)
target_include_directories(r9700_tier1_parity PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    "${ROCM_PATH}/include"
)
target_compile_options(r9700_tier1_parity PRIVATE
    -O3 -pthread -Wall -Wextra -Wno-unused-parameter -D__HIP_PLATFORM_AMD__=1
    ${R9700_CXX_LTO_COMPILE_FLAGS}
)
target_link_options(r9700_tier1_parity PUBLIC -pthread ${R9700_CXX_LTO_LINK_FLAGS})
target_link_libraries(r9700_tier1_parity PUBLIC r9700_runtime)

# Helper function to compile a .hip source with hipcc into a host+device .o
# and emit an unbundled gfx1201 .co for llvm-objdump auditing.
function(r9700_compile_hip_obj OUT_OBJ_VAR SRC_REL)
    set(SRC_ABS "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_REL}")
    get_source_file_property(_SRC_COMPILE_OPTS "${SRC_ABS}" COMPILE_OPTIONS)
    if(NOT _SRC_COMPILE_OPTS)
        set(_SRC_COMPILE_OPTS "")
    endif()
    string(REPLACE "/" "_" FLAT_NAME "${SRC_REL}")
    set(OBJ_OUT "${CMAKE_CURRENT_BINARY_DIR}/hip_objs/${FLAT_NAME}.o")
    set(CO_OUT  "${CMAKE_CURRENT_BINARY_DIR}/hip_objs/${FLAT_NAME}.co")
    get_filename_component(OBJ_DIR "${OBJ_OUT}" DIRECTORY)
    file(MAKE_DIRECTORY "${OBJ_DIR}")

    add_custom_command(
        OUTPUT "${OBJ_OUT}" "${CO_OUT}"
        COMMAND "${HIPCC_EXECUTABLE}" ${R9700_HIP_FLAGS} ${_SRC_COMPILE_OPTS}
                "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
                "-I${CMAKE_CURRENT_SOURCE_DIR}/src"
                "-I${ROCM_PATH}/include"
                -MD -MF "${OBJ_OUT}.d"
                -c "${SRC_ABS}" -o "${OBJ_OUT}"
        COMMAND "${HIPCC_EXECUTABLE}" ${R9700_HIP_FLAGS} ${_SRC_COMPILE_OPTS}
                --cuda-device-only --no-gpu-bundle-output
                "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
                "-I${CMAKE_CURRENT_SOURCE_DIR}/src"
                "-I${ROCM_PATH}/include"
                -c "${SRC_ABS}" -o "${CO_OUT}"
        DEPENDS "${SRC_ABS}"
        DEPFILE "${OBJ_OUT}.d"
        COMMENT "Building HIP object & gfx1201 .co for ${SRC_REL}"
        VERBATIM
    )
    set_source_files_properties("${OBJ_OUT}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    set(${OUT_OBJ_VAR} "${OBJ_OUT}" PARENT_SCOPE)
endfunction()

function(r9700_add_hip_executable TARGET_NAME)
    set(HIP_SRCS ${ARGN})
    set(ALL_EXIST TRUE)
    foreach(S IN LISTS HIP_SRCS)
        if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${S}")
            set(ALL_EXIST FALSE)
        endif()
    endforeach()
    if(NOT ALL_EXIST)
        message(STATUS "Skipping ${TARGET_NAME} (pending source files)")
        return()
    endif()

    set(OBJS "")
    set(CPP_SRCS "")
    foreach(S IN LISTS HIP_SRCS)
        if(S MATCHES "\\.hip$")
            r9700_compile_hip_obj(THIS_OBJ "${S}")
            list(APPEND OBJS "${THIS_OBJ}")
        else()
            list(APPEND CPP_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/${S}")
        endif()
    endforeach()

    add_executable(${TARGET_NAME} ${CPP_SRCS} ${OBJS})
    set_target_properties(${TARGET_NAME} PROPERTIES
        LINKER_LANGUAGE CXX
        BUILD_RPATH "${R9700_ROCM_LIB_DIR}"
        INSTALL_RPATH "${R9700_ROCM_LIB_DIR}"
    )
    target_include_directories(${TARGET_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        "${ROCM_PATH}/include"
    )
    target_compile_options(${TARGET_NAME} PRIVATE
        -O3 -Wall -Wextra -Wno-unused-parameter -D__HIP_PLATFORM_AMD__
        ${R9700_CXX_LTO_COMPILE_FLAGS}
    )
    target_link_options(${TARGET_NAME} PRIVATE ${R9700_CXX_LTO_LINK_FLAGS})
    target_link_libraries(${TARGET_NAME} PRIVATE r9700_runtime ${R9700_AMDHIP64_LIB})
endfunction()

# T0: CPU runtime unit test
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_cpu.cpp")
    add_executable(test_runtime_cpu tests/test_runtime_cpu.cpp)
    target_compile_options(test_runtime_cpu PRIVATE
        -O3 -Wall -Wextra -Wno-unused-parameter -D__HIP_PLATFORM_AMD__
        ${R9700_CXX_LTO_COMPILE_FLAGS}
    )
    target_link_options(test_runtime_cpu PRIVATE ${R9700_CXX_LTO_LINK_FLAGS})
    target_link_libraries(test_runtime_cpu PRIVATE r9700_runtime)
endif()

# T1: Fused ConvRot / RMSNorm+Mod / QK-RoPE / Segmented Residual
r9700_add_hip_executable(bench_fused_ops
    src/kernels/convrot_quant.hip
    src/kernels/rmsnorm_rope.hip
    src/kernels/residual.hip
    benches/bench_fused_ops.hip
)

# T2: Native gfx1201 Wave32 WMMA INT8 GEMM + GEMV
r9700_add_hip_executable(bench_gemm_i8
    src/kernels/gemm_i8_wmma.hip
    benches/bench_gemm_i8.hip
)
if(TARGET bench_gemm_i8 AND R9700_HIPBLASLT_LIB)
    target_compile_definitions(bench_gemm_i8 PRIVATE R9700_HAS_HIPBLASLT=1)
    target_link_libraries(bench_gemm_i8 PRIVATE ${R9700_HIPBLASLT_LIB})
endif()

# T3: Native gfx1201 Wave32 WMMA Dense & Spark/Sol Attention
r9700_add_hip_executable(bench_attn
    src/kernels/attn_dense_wmma.hip
    src/kernels/attn_spark_wmma.hip
    benches/bench_attn.hip
)

# T4: Full Phase 0 H3 DiTBlock + HIP Graph + Async AdaLN DMA
r9700_add_hip_executable(bench_phase0_block
    src/kernels/convrot_quant.hip
    src/kernels/rmsnorm_rope.hip
    src/kernels/residual.hip
    src/kernels/gemm_i8_wmma.hip
    src/kernels/attn_dense_wmma.hip
    src/kernels/attn_spark_wmma.hip
    src/models/h3/h3_adaln_split.hip
    src/models/h3/h3_block.cpp
    benches/bench_phase0_block.hip
)

# P1-A.4: 50-Layer AdaLN Precomputation (Unpruned Dual-Buffer INT8 WMMA + Pruned Small-Dim)
r9700_add_hip_executable(bench_adaln_precompute
    src/kernels/convrot_quant.hip
    src/kernels/rmsnorm_rope.hip
    src/kernels/residual.hip
    src/kernels/gemm_i8_wmma.hip
    src/kernels/attn_dense_wmma.hip
    src/kernels/attn_spark_wmma.hip
    src/models/h3/h3_adaln_split.hip
    src/models/h3/h3_adaln_precompute.hip
    src/models/h3/h3_block.cpp
    src/models/h3/h3_adaln_precompute.cpp
    benches/bench_adaln_precompute.hip
)

# P1-B: Non-Block Modules (TimeEmbedder / TokenRefiner / PatchEmbed / RoPE / FinalLayer) + Turbo v1.1 LoRA Fold
r9700_add_hip_executable(test_p1_modules
    src/kernels/bf16_gemm.hip
    src/kernels/convrot_quant.hip
    src/kernels/rmsnorm_rope.hip
    src/kernels/residual.hip
    src/kernels/gemm_i8_wmma.hip
    src/kernels/attn_dense_wmma.hip
    src/kernels/attn_spark_wmma.hip
    src/models/h3/h3_adaln_split.hip
    src/models/h3/h3_block.cpp
    src/models/h3/h3_modules.hip
    src/models/h3/h3_modules.cpp
    src/models/h3/h3_lora_fold.hip
    src/models/h3/h3_lora_fold.cpp
    tests/test_p1_modules.hip
)
if(TARGET test_p1_modules AND R9700_HIPBLASLT_LIB)
    target_link_libraries(test_p1_modules PRIVATE ${R9700_HIPBLASLT_LIB})
endif()

# P1-D (CPU): Dual-Clock Euler Sampler + SafetensorsWriter + CondIO unit test
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sampler_cpu.cpp")
    add_executable(test_sampler_cpu
        src/models/h3/h3_sampler.cpp
        src/models/h3/h3_cond_io.cpp
        tests/test_sampler_cpu.cpp
    )
    target_include_directories(test_sampler_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        "${ROCM_PATH}/include"
    )
    target_compile_options(test_sampler_cpu PRIVATE
        -O3 -Wall -Wextra -Wno-unused-parameter -D__HIP_PLATFORM_AMD__
        ${R9700_CXX_LTO_COMPILE_FLAGS}
    )
    target_link_options(test_sampler_cpu PRIVATE ${R9700_CXX_LTO_LINK_FLAGS})
    target_link_libraries(test_sampler_cpu PRIVATE r9700_runtime)
endif()

# P1-C: 50-Layer Resident H3Model Numerical & HIP Graph Parity Gate
r9700_add_hip_executable(test_50layer_parity
    src/kernels/bf16_gemm.hip
    src/kernels/convrot_quant.hip
    src/kernels/rmsnorm_rope.hip
    src/kernels/residual.hip
    src/kernels/gemm_i8_wmma.hip
    src/kernels/attn_dense_wmma.hip
    src/kernels/attn_spark_wmma.hip
    src/models/h3/h3_adaln_split.hip
    src/models/h3/h3_adaln_precompute.hip
    src/models/h3/h3_adaln_precompute.cpp
    src/models/h3/h3_block.cpp
    src/models/h3/h3_modules.hip
    src/models/h3/h3_modules.cpp
    src/models/h3/h3_lora_fold.hip
    src/models/h3/h3_lora_fold.cpp
    src/models/h3/h3_model.cpp
    src/models/h3/h3_model_modes.cpp
    tests/test_50layer_parity.hip
)
if(TARGET test_50layer_parity AND R9700_HIPBLASLT_LIB)
    target_link_libraries(test_50layer_parity PRIVATE r9700_tier1_parity ${R9700_HIPBLASLT_LIB})
endif()

# P1-D: Full End-to-End Bare-Metal H3 DiT Runner (50L + Dual-Clock Euler + LoRA Fold + HIP Graph)
r9700_add_hip_executable(h3_dit_run
    src/kernels/bf16_gemm.hip
    src/kernels/convrot_quant.hip
    src/kernels/rmsnorm_rope.hip
    src/kernels/residual.hip
    src/kernels/gemm_i8_wmma.hip
    src/kernels/attn_dense_wmma.hip
    src/kernels/attn_spark_wmma.hip
    src/models/h3/h3_adaln_split.hip
    src/models/h3/h3_adaln_precompute.hip
    src/models/h3/h3_adaln_precompute.cpp
    src/models/h3/h3_block.cpp
    src/models/h3/h3_modules.hip
    src/models/h3/h3_modules.cpp
    src/models/h3/h3_lora_fold.hip
    src/models/h3/h3_lora_fold.cpp
    src/models/h3/h3_model.cpp
    src/models/h3/h3_model_modes.cpp
    src/app/h3_dit_run.cpp
)
if(TARGET h3_dit_run AND R9700_HIPBLASLT_LIB)
    target_compile_definitions(h3_dit_run PRIVATE R9700_HAVE_H3_MODEL=1)
    target_link_libraries(h3_dit_run PRIVATE r9700_tier1_parity ${R9700_HIPBLASLT_LIB})
endif()

# Phase 2 Wave 2 (Lane 2C): VmmPool + MiniMax Audio VAE (CPU & GPU gates)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_audio_vae_cpu.cpp")
    add_executable(test_audio_vae_cpu
        src/codecs/audio_vae/audio_vae.cpp
        tests/test_audio_vae_cpu.cpp
    )
    target_include_directories(test_audio_vae_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        "${ROCM_PATH}/include"
    )
    target_compile_options(test_audio_vae_cpu PRIVATE
        -O3 -Wall -Wextra -Wno-unused-parameter -D__HIP_PLATFORM_AMD__
        ${R9700_CXX_LTO_COMPILE_FLAGS}
    )
    target_link_options(test_audio_vae_cpu PRIVATE ${R9700_CXX_LTO_LINK_FLAGS})
    target_link_libraries(test_audio_vae_cpu PRIVATE r9700_runtime)
endif()

r9700_add_hip_executable(test_audio_vae_gpu
    src/codecs/audio_vae/audio_vae.hip
    src/codecs/audio_vae/audio_vae.cpp
    tests/test_audio_vae_gpu.hip
)

# Phase 2 Wave 2 (Lane 2A): 3D Latent Upscaler BF16 + Video VAE CPU & Stage C GPU gates
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_video_codecs_cpu.cpp")
    add_executable(test_video_codecs_cpu
        src/codecs/upscaler_3d/upscaler_3d.cpp
        src/codecs/video_vae/video_vae.cpp
        tests/test_video_codecs_cpu.cpp
    )
    target_include_directories(test_video_codecs_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        "${ROCM_PATH}/include"
    )
    target_compile_options(test_video_codecs_cpu PRIVATE
        -O3 -Wall -Wextra -Wno-unused-parameter -D__HIP_PLATFORM_AMD__
        ${R9700_CXX_LTO_COMPILE_FLAGS}
    )
    target_link_options(test_video_codecs_cpu PRIVATE ${R9700_CXX_LTO_LINK_FLAGS})
    target_link_libraries(test_video_codecs_cpu PRIVATE r9700_runtime)
endif()

r9700_add_hip_executable(test_upscaler_3d_gpu
    src/kernels/bf16_gemm.hip
    src/codecs/upscaler_3d/upscaler_3d.hip
    src/codecs/upscaler_3d/upscaler_3d.cpp
    src/codecs/upscaler_3d/upscaler_3d_gpu.cpp
    tests/test_upscaler_3d_gpu.hip
)
if(TARGET test_upscaler_3d_gpu AND R9700_HIPBLASLT_LIB)
    target_link_libraries(test_upscaler_3d_gpu PRIVATE ${R9700_HIPBLASLT_LIB})
endif()

r9700_add_hip_executable(test_video_vae_gpu
    src/kernels/bf16_gemm.hip
    src/kernels/convrot_quant.hip
    src/kernels/gemm_i8_wmma.hip
    src/kernels/attn_dense_wmma.hip
    src/codecs/video_vae/video_vae.hip
    src/codecs/video_vae/video_vae_batched.hip
    src/codecs/video_vae/video_vae_attn_q8.hip
    src/codecs/video_vae/video_vae_fast_ffn.hip
    src/codecs/video_vae/video_vae.cpp
    src/codecs/video_vae/video_vae_gpu.cpp
    src/codecs/video_vae/av_mux_io.cpp
    src/codecs/audio_vae/audio_vae.hip
    src/codecs/audio_vae/audio_vae.cpp
    tests/test_video_vae_gpu.hip
)
if(TARGET test_video_vae_gpu AND R9700_HIPBLASLT_LIB)
    target_link_libraries(test_video_vae_gpu PRIVATE ${R9700_HIPBLASLT_LIB})
endif()

r9700_add_hip_executable(test_qwen3vl_gpu
    src/kernels/bf16_gemm.hip
    src/kernels/convrot_quant.hip
    src/kernels/gemm_i8_wmma.hip
    src/codecs/qwen3vl/qwen3vl_encoder.hip
    src/codecs/qwen3vl/qwen3vl_encoder.cpp
    src/codecs/qwen3vl/qwen3vl_cpu_ref.cpp
    src/codecs/qwen3vl/qwen_bpe_tokenizer.cpp
    tests/test_qwen3vl_gpu.hip
)
if(TARGET test_qwen3vl_gpu AND R9700_HIPBLASLT_LIB)
    target_link_libraries(test_qwen3vl_gpu PRIVATE ${R9700_HIPBLASLT_LIB})
endif()

r9700_add_hip_executable(test_gpu_encoders_gpu
    src/kernels/bf16_gemm.hip
    src/codecs/audio_vae/audio_vae_encoder_gpu.hip
    src/codecs/audio_vae/audio_vae_encoder_gpu.cpp
    src/codecs/video_vae/video_vae_encoder_gpu.hip
    src/codecs/video_vae/video_vae_encoder_gpu.cpp
    tests/test_gpu_encoders_gpu.cpp
)
if(TARGET test_gpu_encoders_gpu AND R9700_HIPBLASLT_LIB)
    target_compile_definitions(test_gpu_encoders_gpu PRIVATE R9700_HAS_HIPBLASLT=1)
    target_link_libraries(test_gpu_encoders_gpu PRIVATE r9700_tier1_parity ${R9700_HIPBLASLT_LIB})
endif()

# ---------------- Wave 3 CPU pre-build merge & E2E app targets ----------------
function(r9700_add_cpu_exe TARGET_NAME)
    add_executable(${TARGET_NAME} ${ARGN})
    set_target_properties(${TARGET_NAME} PROPERTIES
        BUILD_RPATH "${R9700_ROCM_LIB_DIR}"
        INSTALL_RPATH "${R9700_ROCM_LIB_DIR}"
    )
    target_include_directories(${TARGET_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        "${ROCM_PATH}/include")
    target_compile_options(${TARGET_NAME} PRIVATE
        -O2 -pthread -Wall -Wextra -Wno-unused-parameter -D__HIP_PLATFORM_AMD__=1
        ${R9700_CXX_LTO_COMPILE_FLAGS}
    )
    target_link_options(${TARGET_NAME} PRIVATE -pthread ${R9700_CXX_LTO_LINK_FLAGS})
    target_link_libraries(${TARGET_NAME} PRIVATE r9700_runtime)
endfunction()

# 1) Tokenizer / Qwen3-VL CPU gates
r9700_add_cpu_exe(test_qwen3vl_cpu
    src/codecs/qwen3vl/qwen_bpe_tokenizer.cpp
    tests/test_qwen3vl_cpu.cpp)

r9700_add_cpu_exe(test_qwen3vl_encoder_cpu
    src/codecs/qwen3vl/qwen3vl_encoder.cpp
    src/codecs/qwen3vl/qwen3vl_cpu_ref.cpp
    src/codecs/qwen3vl/qwen_bpe_tokenizer.cpp
    tests/test_qwen3vl_encoder_cpu.cpp)
target_compile_definitions(test_qwen3vl_encoder_cpu PRIVATE R9700_QWEN3VL_CPU_ONLY=1)

# 2) H3 cond / sampler / pipeline CPU gates
r9700_add_cpu_exe(test_cond_builder_cpu
    src/models/h3/h3_cond_assembler.cpp
    src/models/h3/h3_cond_builder.cpp
    src/models/h3/h3_cond_io.cpp
    src/models/h3/h3_sampler.cpp
    tests/test_cond_builder_cpu.cpp)

r9700_add_cpu_exe(test_cond_assembler_cpu
    src/models/h3/h3_cond_assembler.cpp
    src/models/h3/h3_cond_builder.cpp
    src/models/h3/h3_cond_io.cpp
    src/models/h3/h3_sampler.cpp
    tests/test_cond_assembler_cpu.cpp)

r9700_add_cpu_exe(test_pipeline_runner_cpu
    src/app/h3_cli.cpp
    src/app/h3_pipeline_runner.cpp
    tests/test_pipeline_runner_cpu.cpp)
target_compile_definitions(test_pipeline_runner_cpu PRIVATE R9700_H3_CLI_NO_MAIN=1)
target_link_libraries(test_pipeline_runner_cpu PRIVATE r9700_tier1_parity)

r9700_add_cpu_exe(test_cli_plan_cpu
    src/app/h3_cli.cpp
    tests/test_cli_plan_cpu.cpp)
target_compile_definitions(test_cli_plan_cpu PRIVATE R9700_H3_CLI_NO_MAIN=1)
target_link_libraries(test_cli_plan_cpu PRIVATE r9700_tier1_parity)

r9700_add_cpu_exe(test_twopass_handoff_cpu
    src/app/h3_twopass_handoff.cpp
    src/models/h3/h3_cond_assembler.cpp
    src/models/h3/h3_cond_builder.cpp
    src/models/h3/h3_cond_io.cpp
    src/models/h3/h3_sampler.cpp
    tests/test_twopass_handoff_cpu.cpp)

# 3) Codec / frontend / manifest / schema CPU gates
r9700_add_cpu_exe(test_ref_media_io_cpu
    src/codecs/video_vae/ref_media_io.cpp
    src/models/h3/h3_cond_builder.cpp
    src/codecs/qwen3vl/qwen_bpe_tokenizer.cpp
    tests/test_ref_media_io_cpu.cpp)

r9700_add_cpu_exe(test_video_vae_encoder_cpu
    src/codecs/video_vae/video_vae_encoder_cpu.cpp
    src/codecs/upscaler_3d/upscaler_3d.cpp
    tests/test_video_vae_encoder_cpu.cpp)

r9700_add_cpu_exe(test_qwen3vl_prompt_cache_cpu
    src/codecs/qwen3vl/qwen3vl_prompt_cache.cpp
    src/codecs/qwen3vl/qwen_bpe_tokenizer.cpp
    tests/test_qwen3vl_prompt_cache_cpu.cpp)

r9700_add_cpu_exe(test_stage_a_frontend_cpu
    src/app/h3_stage_a_frontend.cpp
    src/models/h3/h3_cond_assembler.cpp
    src/models/h3/h3_cond_builder.cpp
    src/models/h3/h3_cond_io.cpp
    src/models/h3/h3_sampler.cpp
    src/codecs/video_vae/ref_media_io.cpp
    src/codecs/qwen3vl/qwen3vl_prompt_cache.cpp
    src/codecs/qwen3vl/qwen_bpe_tokenizer.cpp
    tests/test_stage_a_frontend_cpu.cpp)

r9700_add_cpu_exe(test_release_manifest_cpu
    src/app/h3_release_manifest.cpp
    tests/test_release_manifest_cpu.cpp)

add_executable(test_schema_compat_cpu
    src/runtime/safetensors.cpp
    src/runtime/safetensors_writer.cpp
    src/codecs/audio_vae/audio_vae.cpp
    src/codecs/video_vae/video_vae.cpp
    src/codecs/upscaler_3d/upscaler_3d.cpp
    tests/test_schema_compat.cpp)
target_include_directories(test_schema_compat_cpu PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    "${ROCM_PATH}/include")
target_compile_options(test_schema_compat_cpu PRIVATE
    -O2 -pthread -Wall -Wextra -Wno-unused-parameter -D__HIP_PLATFORM_AMD__=1
    ${R9700_CXX_LTO_COMPILE_FLAGS}
)
target_link_options(test_schema_compat_cpu PRIVATE -pthread ${R9700_CXX_LTO_LINK_FLAGS})
target_link_libraries(test_schema_compat_cpu PRIVATE r9700_runtime)

# 4) Standalone Doctor & Tier-1 CPU gates
r9700_add_cpu_exe(r9700_doctor
    src/app/doctor.cpp)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_h3_ref_av_encoders_cpu.cpp")
    r9700_add_cpu_exe(test_h3_ref_av_encoders_cpu tests/test_h3_ref_av_encoders_cpu.cpp)
    target_link_libraries(test_h3_ref_av_encoders_cpu PRIVATE r9700_tier1_parity)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_h3_cli_twopass_cpu.cpp")
    r9700_add_cpu_exe(test_h3_cli_twopass_cpu tests/test_h3_cli_twopass_cpu.cpp)
    target_link_libraries(test_h3_cli_twopass_cpu PRIVATE r9700_tier1_parity)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_h3_full_modes_cpu.cpp")
    r9700_add_cpu_exe(test_h3_full_modes_cpu tests/test_h3_full_modes_cpu.cpp)
    target_link_libraries(test_h3_full_modes_cpu PRIVATE r9700_tier1_parity)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_h3_mode_runtime_cpu.cpp")
    r9700_add_cpu_exe(test_h3_mode_runtime_cpu tests/test_h3_mode_runtime_cpu.cpp)
    target_link_libraries(test_h3_mode_runtime_cpu PRIVATE r9700_tier1_parity)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_h3_tier1_bridge_cpu.cpp")
    r9700_add_cpu_exe(test_h3_tier1_bridge_cpu tests/test_h3_tier1_bridge_cpu.cpp)
    target_link_libraries(test_h3_tier1_bridge_cpu PRIVATE r9700_tier1_parity)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_h3_server_parity_api_cpu.cpp")
    r9700_add_cpu_exe(test_h3_server_parity_api_cpu tests/test_h3_server_parity_api_cpu.cpp)
    target_link_libraries(test_h3_server_parity_api_cpu PRIVATE r9700_tier1_parity)
endif()

# 5) Single-binary CLI & Single-Queue HTTP Server with full GPU + Tier-1 parity backend
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/app/h3_full_backend.cpp" AND R9700_HIPBLASLT_LIB)
    set(R9700_FULL_PIPELINE_COMMON_SRCS
        src/kernels/bf16_gemm.hip
        src/kernels/convrot_quant.hip
        src/kernels/rmsnorm_rope.hip
        src/kernels/residual.hip
        src/kernels/gemm_i8_wmma.hip
        src/kernels/attn_dense_wmma.hip
        src/kernels/attn_spark_wmma.hip
        src/models/h3/h3_adaln_split.hip
        src/models/h3/h3_adaln_precompute.hip
        src/models/h3/h3_modules.hip
        src/models/h3/h3_lora_fold.hip
        src/codecs/video_vae/video_vae.hip
        src/codecs/video_vae/video_vae_batched.hip
        src/codecs/video_vae/video_vae_attn_q8.hip
        src/codecs/video_vae/video_vae_fast_ffn.hip
        src/codecs/qwen3vl/qwen3vl_encoder.hip
        src/codecs/audio_vae/audio_vae.hip
        src/codecs/audio_vae/audio_vae_encoder_gpu.hip
        src/codecs/video_vae/video_vae_encoder_gpu.hip
        src/codecs/upscaler_3d/upscaler_3d.hip
        src/app/h3_full_backend.cpp
        src/app/h3_full_parity_runner.cpp
        src/app/h3_pipeline_runner.cpp
        src/app/h3_stage_a_frontend.cpp
        src/models/h3/h3_block.cpp
        src/models/h3/h3_model.cpp
        src/models/h3/h3_model_modes.cpp
        src/models/h3/h3_modules.cpp
        src/models/h3/h3_adaln_precompute.cpp
        src/models/h3/h3_lora_fold.cpp
        src/codecs/video_vae/video_vae.cpp
        src/codecs/video_vae/video_vae_gpu.cpp
        src/codecs/video_vae/video_vae_encoder_cpu.cpp
        src/codecs/video_vae/video_vae_encoder_gpu.cpp
        src/codecs/video_vae/av_mux_io.cpp
        src/codecs/qwen3vl/qwen3vl_encoder.cpp
        src/codecs/qwen3vl/qwen3vl_cpu_ref.cpp
        src/codecs/qwen3vl/qwen3vl_prompt_cache.cpp
        src/codecs/audio_vae/audio_vae.cpp
        src/codecs/audio_vae/audio_vae_encoder_gpu.cpp
        src/codecs/upscaler_3d/upscaler_3d.cpp
        src/codecs/upscaler_3d/upscaler_3d_gpu.cpp)

    r9700_add_hip_executable(h3_cli
        ${R9700_FULL_PIPELINE_COMMON_SRCS}
        src/app/h3_cli.cpp)
    if(TARGET h3_cli)
        target_compile_definitions(h3_cli PRIVATE R9700_HAVE_FULL_PIPELINE=1 R9700_HAVE_H3_MODEL=1 R9700_HAS_HIPBLASLT=1)
        target_link_libraries(h3_cli PRIVATE r9700_tier1_parity ${R9700_HIPBLASLT_LIB})
    endif()

    r9700_add_hip_executable(h3_server
        ${R9700_FULL_PIPELINE_COMMON_SRCS}
        src/app/h3_cli.cpp
        src/app/h3_server.cpp)
    if(TARGET h3_server)
        target_compile_definitions(h3_server PRIVATE R9700_H3_CLI_NO_MAIN=1 R9700_HAVE_FULL_PIPELINE=1 R9700_HAVE_H3_MODEL=1 R9700_HAS_HIPBLASLT=1)
        target_link_libraries(h3_server PRIVATE r9700_tier1_parity ${R9700_HIPBLASLT_LIB})
    endif()
else()
    r9700_add_cpu_exe(h3_cli src/app/h3_cli.cpp)
    target_link_libraries(h3_cli PRIVATE r9700_tier1_parity)
    r9700_add_cpu_exe(h3_server src/app/h3_server.cpp)
    target_link_libraries(h3_server PRIVATE r9700_tier1_parity)
endif()

foreach(_inst_tgt h3_cli h3_server r9700_doctor)
    if(TARGET ${_inst_tgt})
        install(TARGETS ${_inst_tgt} RUNTIME DESTINATION bin)
    endif()
endforeach()
