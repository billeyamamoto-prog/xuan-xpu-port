cmake_minimum_required(VERSION 3.24)
project(xpu_vae_perf_opt LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---------------------------------------------------------------------------
# Fast-path compile gates (see BUILD.md / NOTES-IMPL.md):
#   XPU_USE_ONEDNN        — oneDNN 2026.1 conv/deconv/matmul primitives on a
#                           SYCL GPU engine (conv3d, conv1d, conv_transpose1d,
#                           linear, attention, SwiGLU GEMMs). Requires the
#                           SYCL build; host-only builds keep it OFF and the
#                           fast-path methods return false (scalar fallback).
#   XPU_USE_XMX_KERNELS   — module SYCL helper kernels (attention online-softmax
#                           + normalize epilogues, SwiGLU silu-mul epilogue,
#                           RVQ distance, f16 isfinite check, bf16 conversions).
# Both default OFF; on the B70 enable both together with -DXPU_BUILD_SYCL=ON.
# ---------------------------------------------------------------------------
# phase 22: the superbuild b70 preset turns XPU_BUILD_SYCL=ON but does not know
# this module's gates.  Like xpu-video-vae-encode's XPU_VAE_USE_ONEDNN (phase
# 17), default XPU_USE_ONEDNN to ON when oneDNN is findable.  option() keeps an
# explicit -DXPU_USE_ONEDNN=OFF from the command line (cache value wins over the
# default), so the user can still turn the gate off.  XPU_USE_XMX_KERNELS is a
# superbuild-wide option (module_config.cmake sets it ON by default in the b70
# preset); its option() here is a no-op when the cache already has it.
find_package(DNNL QUIET)
if(DNNL_FOUND)
    set(_xpu_vpo_onednn_default ON)
else()
    set(_xpu_vpo_onednn_default OFF)
endif()
option(XPU_BUILD_SYCL "Build SYCL device path (requires DPC++/oneAPI 2026.2)" OFF)
option(XPU_USE_ONEDNN "Enable oneDNN 2026.1 fast paths (B70)" ${_xpu_vpo_onednn_default})
option(XPU_USE_XMX_KERNELS "Enable module SYCL helper kernels (B70)" OFF)

# ---------------------------------------------------------------------------
# Host library + test — compiles on any C++20 host (no GPU, no DPC++, no
# oneDNN). Fast-path methods validate args and return false (scalar fallback).
# ---------------------------------------------------------------------------
add_library(xpu_vae_perf_opt_host STATIC
    include/vae_perf_opt.hpp
    src/vae_perf_opt.cpp
)
target_compile_options(xpu_vae_perf_opt_host PRIVATE -Wall -Wextra -O2)

add_executable(xpu_vae_perf_opt_test
    tests/test_vae_perf_opt.cpp
)
target_link_libraries(xpu_vae_perf_opt_test PRIVATE xpu_vae_perf_opt_host)

# ---------------------------------------------------------------------------
# SYCL device build — on B70 with oneAPI DPC++ 2026.2 (+ oneDNN 2026.1):
#   cmake -S xpu-vae-perf-opt -B build_sycl -DXPU_BUILD_SYCL=ON \
#         -DXPU_USE_ONEDNN=ON -DXPU_USE_XMX_KERNELS=ON
#   cmake --build build_sycl -j
# ---------------------------------------------------------------------------
if(XPU_BUILD_SYCL)
    find_package(SYCL REQUIRED)
    add_library(xpu_vae_perf_opt_sycl STATIC
        include/vae_perf_opt.hpp
        src/vae_perf_opt.cpp
    )
    target_compile_options(xpu_vae_perf_opt_sycl PRIVATE -fsycl -O3)
    target_link_libraries(xpu_vae_perf_opt_sycl PRIVATE SYCL::sycl)

    if(XPU_USE_XMX_KERNELS)
        target_compile_definitions(xpu_vae_perf_opt_sycl PRIVATE XPU_USE_XMX_KERNELS)
    endif()

    if(XPU_USE_ONEDNN)
        find_package(DNNL REQUIRED)  # oneDNN exports DNNL::dnnl (and DNNL::dnnl_compat)
        target_compile_definitions(xpu_vae_perf_opt_sycl PRIVATE XPU_USE_ONEDNN)
        target_link_libraries(xpu_vae_perf_opt_sycl PRIVATE DNNL::dnnl)
        if(TARGET DNNL::dnnl_compat)
            target_link_libraries(xpu_vae_perf_opt_sycl PRIVATE DNNL::dnnl_compat)
        endif()
    endif()
endif()

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------
install(TARGETS xpu_vae_perf_opt_host ARCHIVE DESTINATION lib)
install(TARGETS xpu_vae_perf_opt_test RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/xpu_vae_perf_opt)
