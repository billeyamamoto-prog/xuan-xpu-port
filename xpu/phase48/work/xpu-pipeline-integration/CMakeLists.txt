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
    # phase 43: the real-module headers (qwen3vl_encoder_xpu.hpp, ...) also need
    # the shared host SYCL stub / VMM headers on the include path.  The
    # superbuild has common/ first; for standalone builds add them here too.
    list(APPEND MODULE_INCLUDE_DIRS
        "${XPU_MODULE_ROOT}/xpu-qwen3vl-encoder/include"   # item 23: Qwen3VL TE
        "${XPU_MODULE_ROOT}/xpu-video-vae-encode/include"  # item 17: video VAE enc
        "${XPU_MODULE_ROOT}/xpu-av-vd/include"             # item 27: audio VAE
        "${XPU_MODULE_ROOT}/xpu-vmm-staging-allocator/include"  # VmmStagingAllocator
        "${XPU_MODULE_ROOT}/xpu-superbuild/common"         # shared host SYCL stub
    )
    include_directories(${MODULE_INCLUDE_DIRS})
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
if(XPU_PIPELINE_USE_REAL_MODULES)
    # phase 43: must come AFTER add_library (was called before the target
    # existed -> configure error "target ... is not built by this project").
    target_compile_definitions(xpu_pipeline_integration_host
        PRIVATE XPU_PIPELINE_USE_REAL_MODULES)
    # The Stage-A pipeline header checks XPU_PIPELINE_USE_REAL_MODULES in the
    # integration test driver as well (test_integration.cpp includes
    # host_modules.hpp), so the definition is PUBLIC on the library.
    target_compile_definitions(xpu_pipeline_integration_host
        INTERFACE XPU_PIPELINE_USE_REAL_MODULES)
    # phase 43: link the real module host libraries the P3 adapters wrap
    # (Qwen3VLEncoderXpu / VideoVaeEncoderXpu / AudioVaeXpu).  Target names as
    # exposed by the module CMakeLists (present when built through xpu-superbuild
    # or when xpu-pipeline's real-modules block added the modules).
    # phase 48: in the SYCL build (-fsycl) the adapters call the real SYCL
    # module symbols (sycl::_V1::queue types): link the SYCL-built TE target
    # (xpu_qwen3vl_encoder_sycl) and the SYCL vmm allocator when present.
    set(_real_targets xpu_qwen3vl_encoder_host xpu_video_vae_encode xpu_av_vd)
    if(TARGET xpu_qwen3vl_encoder_sycl)
        list(REMOVE_ITEM _real_targets xpu_qwen3vl_encoder_host)
        list(APPEND _real_targets xpu_qwen3vl_encoder_sycl)
    endif()
    if(TARGET xpu_vmm_staging_allocator_sycl)
        list(APPEND _real_targets xpu_vmm_staging_allocator_sycl)
    endif()
    foreach(_real IN LISTS _real_targets)
        if(TARGET ${_real})
            target_link_libraries(xpu_pipeline_integration_host PUBLIC ${_real})
        else()
            message(WARNING "xpu_pipeline_integration: XPU_PIPELINE_USE_REAL_MODULES=ON but target ${_real} is missing")
        endif()
    endforeach()
endif()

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
# Phase 43 (item 128): real IDiT adapter (backend seam) / CFG wiring / stage
# boundary buffer allocator host tests.  CPU-only (no GPU queue, no weights).
# ---------------------------------------------------------------------------
add_executable(xpu_p43_dit_adapter_test
    tests/test_p43_dit_adapter.cpp
)
target_include_directories(xpu_p43_dit_adapter_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${XPU_MODULE_ROOT}/xpu-pipeline/include)
foreach(_dep xpu_pipeline xpu_pipeline_integration_host xpu_missing_modules_host
             xpu_vmm_staging_allocator_host)
    if(TARGET ${_dep})
        target_link_libraries(xpu_p43_dit_adapter_test PRIVATE ${_dep})
    endif()
endforeach()
if(NOT TARGET xpu_pipeline)
    target_link_libraries(xpu_p43_dit_adapter_test PRIVATE xpu_pipeline_integration_host)
endif()

# phase 43: P3 real adapters host smoke test — only with real modules ON.
if(XPU_PIPELINE_USE_REAL_MODULES)
    add_executable(xpu_p43_real_adapters_test
        tests/test_p43_real_adapters.cpp
    )
    target_include_directories(xpu_p43_real_adapters_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${XPU_MODULE_ROOT}/xpu-pipeline/include)
    foreach(_dep xpu_pipeline xpu_pipeline_integration_host xpu_missing_modules_host
                 xpu_vmm_staging_allocator_host)
        if(TARGET ${_dep})
            target_link_libraries(xpu_p43_real_adapters_test PRIVATE ${_dep})
        endif()
    endforeach()
endif()

# ---------------------------------------------------------------------------
# phase 48 (item 136): SYCL path (icpx -fsycl): compile the integration host
# lib with the real SYCL headers under a DPC++ compiler (the host build keeps
# the host stub).  A no-op genex for g++/clang++.
# ---------------------------------------------------------------------------
target_compile_options(xpu_pipeline_integration_host PRIVATE
    $<$<CXX_COMPILER_ID:Intel,IntelLLVM>:-fsycl>)
target_link_options(xpu_pipeline_integration_host PUBLIC
    $<$<CXX_COMPILER_ID:Intel,IntelLLVM>:-fsycl>)
if(TARGET xpu_p43_dit_adapter_test)
    target_compile_options(xpu_p43_dit_adapter_test PRIVATE
        $<$<CXX_COMPILER_ID:Intel,IntelLLVM>:-fsycl>)
endif()

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------
install(TARGETS xpu_pipeline_integration_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_pipeline_integration)
