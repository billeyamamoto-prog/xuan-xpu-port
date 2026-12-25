cmake_minimum_required(VERSION 3.24)
project(xpu_pipeline_integration LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# Include directories for delivered sibling modules (items 33/35/40/42/44).
# Assumes all xpu-* tarballs extracted into the same parent directory.
# Adjust XPU_MODULE_ROOT if extracted elsewhere.
# ---------------------------------------------------------------------------
if(DEFINED ENV{XPU_MODULE_ROOT})
    set(XPU_MODULE_ROOT "$ENV{XPU_MODULE_ROOT}")
else()
    # Default: sibling directories under the same parent as this item
    get_filename_component(XPU_MODULE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
endif()

set(MODULE_INCLUDE_DIRS
    "${XPU_MODULE_ROOT}/xpu-pipeline/include"          # item 33 pipeline skeleton
    "${XPU_MODULE_ROOT}/xpu-missing-modules/include"   # item 35 tokenizer/sampler/mux
    "${XPU_MODULE_ROOT}/xpu-conditioning/include"      # item 40 conditioning
    "${XPU_MODULE_ROOT}/xpu-preprocess/include"        # item 42 preprocess
    "${XPU_MODULE_ROOT}/xpu-elementwise/include"       # item 44 elementwise
)

include_directories(${MODULE_INCLUDE_DIRS}
                    ${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---------------------------------------------------------------------------
# P3 option: use real module prototypes (items 17/23/27) via adapter classes
# instead of host stubs. Requires the corresponding xpu-* tarballs extracted
# as siblings (for their include/ dirs) and -DXPU_PIPELINE_USE_REAL_MODULES=ON.
# Device-required modules probe/plan on host; encode/decode stage() calls
# need B70/SYCL and report "needs B70/SYCL".
# ---------------------------------------------------------------------------
option(XPU_PIPELINE_USE_REAL_MODULES "Use real module prototypes via P3 adapters" OFF)

if(XPU_PIPELINE_USE_REAL_MODULES)
    list(APPEND MODULE_INCLUDE_DIRS
        "${XPU_MODULE_ROOT}/xpu-qwen3vl-encoder/include"   # item 23: Qwen3VL TE
        "${XPU_MODULE_ROOT}/xpu-video-vae-encode/include"  # item 17: video VAE enc
        "${XPU_MODULE_ROOT}/xpu-av-vd/include"             # item 27: audio VAE
    )
    include_directories(${MODULE_INCLUDE_DIRS})
    target_compile_definitions(xpu_pipeline_integration_host
        PRIVATE XPU_PIPELINE_USE_REAL_MODULES)
    message(STATUS "xpu_pipeline_integration: P3 real-module adapters enabled "
                   "(XPU_PIPELINE_USE_REAL_MODULES=ON)")
endif()

# ---------------------------------------------------------------------------
# Host modules library (wraps delivered modules into pipeline interfaces)
# ---------------------------------------------------------------------------
add_library(xpu_pipeline_integration_host STATIC
    include/pipeline_integration.hpp
    include/host_modules.hpp
    include/sycl_compat.hpp
    src/host_modules.cpp
    src/pipeline_integration_main.cpp
)
target_compile_options(xpu_pipeline_integration_host PRIVATE -Wall -Wextra -O2)

# ---------------------------------------------------------------------------
# Integration test driver
# ---------------------------------------------------------------------------
add_executable(xpu_pipeline_integration_test
    tests/test_integration.cpp
)
# Dependencies on sibling module host libraries (present when built through
# xpu-superbuild; module order puts pipeline/missing-modules/conditioning/
# preprocess/elementwise before this module).
foreach(_dep xpu_pipeline xpu_missing_modules_host xpu_conditioning_host
             xpu_preprocess_host xpu_elementwise_host)
    if(TARGET ${_dep})
        target_link_libraries(xpu_pipeline_integration_host PUBLIC ${_dep})
    endif()
endforeach()
target_link_libraries(xpu_pipeline_integration_test PRIVATE xpu_pipeline_integration_host)

# ---------------------------------------------------------------------------
# Phase 42 (item 126): Stage A contract / staged VRAM plan / stage transition
# host tests. Includes xpu-pipeline's new headers (pipeline_stages.hpp,
# stage_plan_manager.hpp), which live in the sibling xpu-pipeline/include dir.
# ---------------------------------------------------------------------------
add_executable(xpu_pipeline_stages_test
    tests/test_pipeline_stages.cpp
)
target_include_directories(xpu_pipeline_stages_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${XPU_MODULE_ROOT}/xpu-pipeline/include)
foreach(_dep xpu_pipeline xpu_pipeline_integration_host xpu_missing_modules_host
             xpu_vmm_staging_allocator_host)
    if(TARGET ${_dep})
        target_link_libraries(xpu_pipeline_stages_test PRIVATE ${_dep})
    endif()
endforeach()
if(NOT TARGET xpu_pipeline)
    target_link_libraries(xpu_pipeline_stages_test PRIVATE xpu_pipeline_integration_host)
endif()

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------
install(TARGETS xpu_pipeline_integration_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_pipeline_integration)
