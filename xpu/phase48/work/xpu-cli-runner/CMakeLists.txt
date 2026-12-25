cmake_minimum_required(VERSION 3.24)
project(xpu_cli_runner LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# Include directories for delivered sibling modules (items 33/35/40/42/44/46).
# Assumes all xpu-* tarballs extracted into the same parent directory.
# Adjust XPU_MODULE_ROOT if extracted elsewhere.
# ---------------------------------------------------------------------------
if(DEFINED ENV{XPU_MODULE_ROOT})
    set(XPU_MODULE_ROOT "$ENV{XPU_MODULE_ROOT}")
else()
    get_filename_component(XPU_MODULE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
endif()

set(MODULE_INCLUDE_DIRS
    "${XPU_MODULE_ROOT}/xpu-pipeline/include"          # item 33: pipeline skeleton
    "${XPU_MODULE_ROOT}/xpu-pipeline-integration/include"  # item 46: pipeline integration
    "${XPU_MODULE_ROOT}/xpu-missing-modules/include"   # item 35: tokenizer/sampler/mux
    "${XPU_MODULE_ROOT}/xpu-conditioning/include"      # item 40: conditioning
    "${XPU_MODULE_ROOT}/xpu-preprocess/include"        # item 42: preprocess
    "${XPU_MODULE_ROOT}/xpu-elementwise/include"       # item 44: elementwise
)

include_directories(${MODULE_INCLUDE_DIRS}
                    ${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---------------------------------------------------------------------------
# P3 real-module adapters (items 17/23/27). Compiled only when
# -DXPU_CLI_USE_REAL_MODULES=ON. Requires the corresponding xpu-* tarballs
# extracted as siblings (for their include/ dirs).
# ---------------------------------------------------------------------------
option(XPU_CLI_USE_REAL_MODULES "Use P3 real-module adapters (B70/SYCL needed for device calls)" OFF)

if(XPU_CLI_USE_REAL_MODULES)
    list(APPEND MODULE_INCLUDE_DIRS
        "${XPU_MODULE_ROOT}/xpu-qwen3vl-encoder/include"   # item 23: Qwen3VL TE
        "${XPU_MODULE_ROOT}/xpu-video-vae-encode/include"  # item 17: video VAE enc
        "${XPU_MODULE_ROOT}/xpu-av-vd/include"             # item 27: audio VAE
        "${XPU_MODULE_ROOT}/xpu-vmm-staging-allocator/include"
        "${XPU_MODULE_ROOT}/xpu-superbuild/common"         # shared host SYCL stub
    )
    include_directories(${MODULE_INCLUDE_DIRS})
    message(STATUS "xpu_cli_runner: P3 real-module adapters enabled (XPU_CLI_USE_REAL_MODULES=ON)")
endif()

# ---------------------------------------------------------------------------
# Host executable (C++20, compiles anywhere; SYCL stubs on host)
# ---------------------------------------------------------------------------
# Host library so the unit-test executable can link the implementation
# (phase 16 fix: an EXECUTABLE target cannot be linked into another target).
add_library(xpu_cli_runner_host STATIC
    include/cli_runner.hpp
    src/cli_runner.cpp
)
target_compile_options(xpu_cli_runner_host PRIVATE -Wall -Wextra -O2)
# phase 48: real-module path definition (must be set on the target AFTER it
# exists — the phase-47 block above called target_compile_definitions on
# xpu_cli_runner before add_executable, which only worked with the option OFF).
if(XPU_CLI_USE_REAL_MODULES)
    target_compile_definitions(xpu_cli_runner_host PUBLIC XPU_CLI_USE_REAL_MODULES)
endif()
# phase 48: SYCL path (icpx -fsycl) — the real-module CLI must bind a real
# sycl::queue; under a DPC++ compiler the CLI libs compile with -fsycl.
target_compile_options(xpu_cli_runner_host PRIVATE
    $<$<CXX_COMPILER_ID:Intel,IntelLLVM>:-fsycl>)
target_link_options(xpu_cli_runner_host PUBLIC
    $<$<CXX_COMPILER_ID:Intel,IntelLLVM>:-fsycl>)

add_executable(xpu_cli_runner
    src/main.cpp
)
target_compile_options(xpu_cli_runner PRIVATE -Wall -Wextra -O2)
target_link_libraries(xpu_cli_runner PRIVATE xpu_cli_runner_host)
# phase 48: B70 real path — link the p6/p13b SYCL runtime TU + the prebuilt
# libp13bdit.so (the weak p6dit_runtime() the P6DiTBackend resolves) + oneDNN
# when the superbuild built them (targets exist under XPU_BUILD_SYCL).
if(TARGET xpu_dit_p6_sycl_runtime)
    target_link_libraries(xpu_cli_runner PRIVATE xpu_dit_p6_sycl_runtime)
    if(XPU_P13BDIT_LIB)
        target_link_libraries(xpu_cli_runner PRIVATE ${XPU_P13BDIT_LIB})
        get_filename_component(_p13b_dir "${XPU_P13BDIT_LIB}" DIRECTORY)
        set_target_properties(xpu_cli_runner PROPERTIES
            BUILD_RPATH "${_p13b_dir}" INSTALL_RPATH "${_p13b_dir}")
    endif()
endif()

# ---------------------------------------------------------------------------
# Host unit test driver
# ---------------------------------------------------------------------------
add_executable(xpu_cli_runner_test
    tests/test_cli_runner.cpp
)
# cli-runner depends on the pipeline + pipeline-integration host libraries
# (present when built through xpu-superbuild).
foreach(_dep xpu_pipeline xpu_pipeline_integration_host xpu_missing_modules_host
             xpu_conditioning_host xpu_preprocess_host xpu_elementwise_host
             xpu_vmm_staging_allocator_host)
    if(TARGET ${_dep})
        target_link_libraries(xpu_cli_runner_host PUBLIC ${_dep})
    endif()
endforeach()
target_link_libraries(xpu_cli_runner_test PRIVATE xpu_cli_runner_host)

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------
install(TARGETS xpu_cli_runner RUNTIME DESTINATION bin)
install(TARGETS xpu_cli_runner_test RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/xpu_cli_runner)
