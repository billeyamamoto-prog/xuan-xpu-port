cmake_minimum_required(VERSION 3.24)
project(xpu_pipeline LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include
                    ${CMAKE_CURRENT_SOURCE_DIR}/src)

# ---------------------------------------------------------------------------
# Include paths for the VMM / staging allocator (item 62, P1) and the shared
# sycl_compat stub. These are sibling directories under the bot root when the
# superbuild extracts all xpu-* tarballs together. When built standalone, point
# XPU_VMM_DIR / XPU_COMMON_DIR at the right locations, or add -I manually.
# ---------------------------------------------------------------------------
if(DEFINED ENV{XPU_VMM_DIR})
    set(XPU_VMM_DIR "$ENV{XPU_VMM_DIR}")
else()
    get_filename_component(XPU_VMM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../xpu-vmm-staging-allocator/include" ABSOLUTE)
endif()
if(DEFINED ENV{XPU_COMMON_DIR})
    set(XPU_COMMON_DIR "$ENV{XPU_COMMON_DIR}")
else()
    get_filename_component(XPU_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../xpu-superbuild/common" ABSOLUTE)
endif()

if(EXISTS "${XPU_VMM_DIR}/vmm_staging_allocator.hpp")
    include_directories(${XPU_VMM_DIR})
    message(STATUS "xpu_pipeline: VMM include dir = ${XPU_VMM_DIR}")
endif()
if(EXISTS "${XPU_COMMON_DIR}/sycl_compat.hpp")
    include_directories(${XPU_COMMON_DIR})
    message(STATUS "xpu_pipeline: common include dir = ${XPU_COMMON_DIR}")
endif()

# Host-side orchestration + stubs compile with any C++20 compiler (no GPU).
add_library(xpu_pipeline STATIC
    include/xpu_pipeline.hpp
    include/module_interfaces.hpp
    src/xpu_pipeline.cpp
    src/module_stubs.cpp
    src/pipeline_stages.cpp
    src/stage_plan_manager.cpp
    src/dit_adapter.cpp
)

target_include_directories(xpu_pipeline PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)

# xpu_pipeline.cpp uses the VMM staging allocator (item 62) + check_memory_budget.
# In the superbuild the VMM host library target already exists (module order).
if(TARGET xpu_vmm_staging_allocator_host)
    target_link_libraries(xpu_pipeline PUBLIC xpu_vmm_staging_allocator_host)
endif()

# ---------------------------------------------------------------------------
# Optionally link real module implementations instead of stubs (P3).
# Set XPU_PIPELINE_USE_REAL_MODULES=ON and XPU_PIPELINE_MODULE_DIR at the
# directory containing the real xpu-* module sources (e.g. the bot root).
# Each real module is added via add_subdirectory() and linked into the pipeline.
# Device-only modules (fusion, longctx, XMX kernels, ...) remain stubs on host
# builds; their SYCL targets are built on B70.
# ---------------------------------------------------------------------------
option(XPU_PIPELINE_USE_REAL_MODULES "Link real module implementations instead of stubs" OFF)
set(XPU_PIPELINE_MODULE_DIR "" CACHE STRING "Directory with real module sources (bot root)")

if(XPU_PIPELINE_USE_REAL_MODULES)
    if(NOT XPU_PIPELINE_MODULE_DIR)
        # phase 43: default to the bot root (the parent of this module dir).
        get_filename_component(XPU_PIPELINE_MODULE_DIR
            "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
    endif()
    # Add real module subdirectories that have CMakeLists.txt. Each exposes a
    # host library target named xpu_<module>_host which the pipeline links.
    set(XPU_REAL_MODULES
        xpu-qwen3vl-encoder
        xpu-video-vae-encode
        xpu-av-vd
        xpu-elementwise
        xpu-conditioning
        xpu-preprocess
        xpu-missing-modules
        xpu-lora-upscale
        xpu-xmx-kernels
        xpu-lora-upscale-sycl-kernels
        xpu-conditioning-elementwise-sycl-kernels
        xpu-addguide-reinject-sycl-kernels
        xpu-sparse-attn
        xpu-bf16-attn
        xpu-addguide-multiref
        xpu-vmm-staging-allocator
        xpu-te-vae-stage-runtime
    )
    get_property(_xpup_added_dirs GLOBAL PROPERTY XPU_SUPERBUILD_ADDED_DIRS)
    foreach(mod IN LISTS XPU_REAL_MODULES)
        get_filename_component(mod_dir "${XPU_PIPELINE_MODULE_DIR}/${mod}" ABSOLUTE)
        if(NOT EXISTS "${mod_dir}/CMakeLists.txt")
            continue()
        endif()
        # phase 43: when the superbuild already add_subdirectory'd this module
        # (it adds all modules itself), adding it again duplicates every target
        # -> configure error.  Skip those — the targets already exist and the
        # pipeline/integration link against them.  Normalise both sides (the
        # superbuild records dirs under .../xpu-superbuild/.., CMake 3.28 does
        # not collapse the "..").
        set(_xpup_already_added FALSE)
        foreach(_xpup_ad IN LISTS _xpup_added_dirs)
            get_filename_component(_xpup_ad_norm "${_xpup_ad}" ABSOLUTE)
            if(_xpup_ad_norm STREQUAL mod_dir)
                set(_xpup_already_added TRUE)
                break()
            endif()
        endforeach()
        if(_xpup_already_added)
            message(STATUS "xpu_pipeline: real module ${mod} already added by superbuild (skip add_subdirectory)")
            continue()
        endif()
        message(STATUS "xpu_pipeline: linking real module ${mod}")
        add_subdirectory("${mod_dir}" "${CMAKE_CURRENT_BINARY_DIR}/${mod}")
    endforeach()
    message(STATUS "xpu_pipeline: XPU_PIPELINE_USE_REAL_MODULES=ON — wire real module "
                   "wrappers into host_modules.cpp / module_stubs.cpp adapters")
endif()

install(TARGETS xpu_pipeline ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_pipeline)
