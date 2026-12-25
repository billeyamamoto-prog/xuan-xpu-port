# xpu-superbuild/CMakeLists.txt — unified superbuild for all xpu-* modules.
#
# Integrates every standalone xpu-* module into a single CMake build WITHOUT
# modifying any existing xpu/ path. Each module is added via add_subdirectory()
# (if it has its own CMakeLists.txt) or via inline build rules (if not).
#
# Each module keeps its own include/ directory as a target-scoped include
# path, so duplicate header names (sycl_compat.hpp, bf16_rne.hpp,
# xpu_common.hpp, sycl_kernels.hpp) never collide across modules.
#
# A canonical shared sycl_compat.hpp lives in common/ and is offered to any
# module that wants it; modules that carry their own local copy continue to
# use it unchanged.
#
# Original code, Apache-2.0. Public information only.
# PROTOTYPE: not compiled here (no DPC++ compiler / Arc B70). Host C++20 only.
# Label "not compiled here".
#
# —— 外鄉人 (Orca), xpu-superbuild.

cmake_minimum_required(VERSION 3.24)
project(xpu_superbuild LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Defaults & options
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(XPU_BUILD_SYCL   "Build SYCL device targets (requires DPC++/oneAPI on B70)" OFF)
option(XPU_BUILD_HOST   "Build host C++20 targets" ON)
option(XPU_BUILD_PYTHON "Build/verify Python modules" ON)
option(XPU_BUILD_TESTS  "Build test executables" ON)

set(XPU_SUPERBUILD_BOT_ROOT "${CMAKE_SOURCE_DIR}/.." CACHE STRING
    "Bot root directory containing the xpu-* module directories")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/common)

# VMM / staging allocator include dir (item 62, P1) — needed by stage_runtime
# and the pipeline for vmm_staging_allocator.hpp. Sibling dir under bot root.
get_filename_component(XPU_VMM_INCLUDE_DIR
    "${CMAKE_SOURCE_DIR}/../xpu-vmm-staging-allocator/include" ABSOLUTE)
if(EXISTS "${XPU_VMM_INCLUDE_DIR}/vmm_staging_allocator.hpp")
    include_directories(${XPU_VMM_INCLUDE_DIR})
    message(STATUS "xpu-superbuild: VMM include dir = ${XPU_VMM_INCLUDE_DIR}")
endif()

# ---------------------------------------------------------------------------
# Per-module configuration
# ---------------------------------------------------------------------------
# phase 19: module_config.cmake handles cmake_shim auto-detection
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/module_config.cmake)

# ---------------------------------------------------------------------------
# Host compiler / SYCL compiler detection
# ---------------------------------------------------------------------------
find_program(XPU_CXX_HOST   NAMES g++ clang++ c++)
find_program(XPU_CXX_SYCL   NAMES icpx dpcpp)

# Common compile options.
set(XPU_COMMON_HOST_FLAGS   "-Wall -Wextra -O2")
set(XPU_COMMON_SYCL_FLAGS   "-fsycl -O3 -std=c++20")

message(STATUS "xpu-superbuild: bot root = ${XPU_SUPERBUILD_BOT_ROOT}")
message(STATUS "xpu-superbuild: host compiler = ${XPU_CXX_HOST}")
message(STATUS "xpu-superbuild: SYCL compiler = ${XPU_CXX_SYCL}")
message(STATUS "xpu-superbuild: BUILD_SYCL=${XPU_BUILD_SYCL} BUILD_HOST=${XPU_BUILD_HOST} BUILD_PYTHON=${XPU_BUILD_PYTHON}")

# phase 43: standalone pipeline real-module option.  When ON, the pipeline's
# adapters bind to the already-added real module targets (xpu-qwen3vl-encoder,
# xpu-av-vd, xpu-video-vae-encode, ...) instead of host stubs.  The superbuild
# adds all modules itself, so the pipeline's own add_subdirectory() is skipped.
option(XPU_PIPELINE_USE_REAL_MODULES "Use real module prototypes via P3 adapters" OFF)
set(XPU_PIPELINE_MODULE_DIR "${XPU_SUPERBUILD_BOT_ROOT}" CACHE STRING
    "Directory with real module sources (default: superbuild bot root)")

# ---------------------------------------------------------------------------
# Add each module
# ---------------------------------------------------------------------------
# phase 43: mark superbuild context + pre-register every module dir it is about
# to add, so xpu-pipeline's XPU_PIPELINE_USE_REAL_MODULES block knows these
# modules are (or will be) added by the superbuild and must not add_subdirectory
# them a second time (duplicate targets -> configure error).  The pipeline is
# added before many modules in XPU_SUPERBUILD_MODULES, so the property must be
# populated up front, not only as the loop goes.
set(XPU_SUPERBUILD_ACTIVE TRUE)
foreach(mod IN LISTS XPU_SUPERBUILD_MODULES)
    xpu_superbuild_module_dir(${mod} _xpup_pre_dir)
    if (EXISTS "${_xpup_pre_dir}/CMakeLists.txt")
        set_property(GLOBAL APPEND PROPERTY XPU_SUPERBUILD_ADDED_DIRS "${_xpup_pre_dir}")
    endif()
endforeach()

foreach(mod IN LISTS XPU_SUPERBUILD_MODULES)
    xpu_superbuild_module_dir(${mod} mod_abs_dir)
    set(has_cmake_var MODULE_${mod}_HAS_CMAKE)
    set(std_var       MODULE_${mod}_STD)

    if (NOT ${has_cmake_var})
        # Module has no CMakeLists.txt — build inline from known sources.
        message(STATUS "xpu-superbuild: inline build for ${mod} (${mod_abs_dir})")
        continue()  # handled below in the inline section
    endif()

    # Module has its own CMakeLists.txt — add it as a subdirectory.
    # The module's CMakeLists.txt manages its own include dirs & targets.
    if (EXISTS "${mod_abs_dir}/CMakeLists.txt")
        message(STATUS "xpu-superbuild: add_subdirectory ${mod} -> ${mod_abs_dir}")
        add_subdirectory(${mod_abs_dir} ${CMAKE_CURRENT_BINARY_DIR}/${mod})
    else()
        message(WARNING "xpu-superbuild: ${mod} marked HAS_CMAKE=TRUE but no CMakeLists.txt found at ${mod_abs_dir}")
    endif()
endforeach()

# ---------------------------------------------------------------------------
# phase 19: register the runnable host test executables with CTest
# (host-stub binaries; they execute on CPU only, no SYCL device needed).
# ---------------------------------------------------------------------------
include(CTest)
if(BUILD_TESTING)
    # Names are resolved lazily at CTest time (targets from subdirectories);
    # the superbuild registers only the host-stub CPU test executables.
    set(_xpup19_tests
        xpu_addguide_reinject_sycl_kernels_test
        xpu_audio_vae_encode_test
        xpu_cli_runner_test
        xpu_conditioning_elementwise_sycl_kernels_test
        xpu_conditioning_test
        xpu_controlnet_test
        xpu_cross_attn_grounding_test
        xpu_elementwise_test
        xpu_lora_upscale_sycl_kernels_test
        xpu_pipeline_integration_test
        xpu_pipeline_stages_test
        xpu_p43_dit_adapter_test
        xpu_p43_real_adapters_test
        xpu_preprocess_test
        test_stage_runtime
        test_vmm_staging_allocator
        xpu_xmx_kernels_test
        xpu_sparse_attn_test
        xpu_vae_perf_opt_test)
    foreach(_t IN LISTS _xpup19_tests)
        if(TARGET ${_t})
            add_test(NAME ${_t} COMMAND $<TARGET_FILE:${_t}>)
        endif()
    endforeach()
endif()

# ---------------------------------------------------------------------------
# Inline build rules for modules without their own CMakeLists.txt.
# (All modules now ship their own CMakeLists.txt; this section is reserved.)
# Each module's include/ is added only to its own targets (no cross-module
# header collision).


# ---------------------------------------------------------------------------
# Validation harness (item 48) — Python-only, no compile step.
# ---------------------------------------------------------------------------
if (XPU_BUILD_PYTHON)
    add_custom_target(xpu_validation_harness_python
        COMMAND ${CMAKE_COMMAND} -E echo "xpu-validation-harness: Python module (no build step); run python/harness_core.py"
        COMMENT "xpu-validation-harness: Python module present"
        VERBATIM
    )
endif()

# ---------------------------------------------------------------------------
# ComfyUI gold probe (item new) — Python-only, no compile step.
# ---------------------------------------------------------------------------
if (XPU_BUILD_PYTHON)
    add_custom_target(xpu_comfyui_gold_probe_python
        COMMAND ${CMAKE_COMMAND} -E echo "xpu-comfyui-gold-probe: Python module (no build step); run python/gold_probe.py"
        COMMENT "xpu-comfyui-gold-probe: Python module present"
        VERBATIM
    )
endif()

# ---------------------------------------------------------------------------
# Install rules
# ---------------------------------------------------------------------------
install(DIRECTORY ${XPU_SUPERBUILD_COMMON_DIR}/ DESTINATION include/xpu-superbuild/common)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/BUILD.md
             ${CMAKE_CURRENT_SOURCE_DIR}/README.md
             DESTINATION share/xpu-superbuild)
