cmake_minimum_required(VERSION 3.24)
project(xpu_av_vd LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include
                    ${CMAKE_CURRENT_SOURCE_DIR}/src)

# ---------------------------------------------------------------------------
# Phase 28 (item 102): optional BF16 fast path via xpu-vae-perf-opt.
# XPU_AV_VD_USE_VAE_FASTPATH=ON builds the adapter (VideoVaeDecoderConfig::
# use_vae_fastpath still defaults OFF; the f32 path stays the baseline).
# VAE_PERF_OPT_DIR points at the xpu-vae-perf-opt module tree (include/ +
# src/vae_perf_opt.cpp), built with the same oneDNN 2026.1 / SYCL toolchain.
# ---------------------------------------------------------------------------
option(XPU_AV_VD_USE_VAE_FASTPATH "Enable xpu-vae-perf-opt BF16 fast-path adapter (B70)" OFF)
set(VAE_PERF_OPT_DIR "" CACHE STRING "Path to xpu-vae-perf-opt dir (sibling tree)")
set(VAE_PERF_OPT_SRCS "")

add_library(xpu_av_vd STATIC
    src/sycl_kernels.hpp
    src/sycl_kernels.cpp
    src/av_vd_xpu.cpp
)

# phase 40: host build of the oneDNN f32 gemm path is opt-in (requires the oneDNN
# headers on the include path: /opt/intel/oneapi/dnnl/2026.1/include).  When OFF,
# av_vd_xpu.cpp skips the oneDNN includes and falls back to the scalar kernels.
option(XPU_AV_VD_USE_ONEDNN "Compile the optional oneDNN f32 gemm path in xpu_av_vd (B70)" OFF)
if(XPU_AV_VD_USE_ONEDNN)
    target_compile_definitions(xpu_av_vd PUBLIC XPU_AV_VD_USE_ONEDNN=1)
    target_include_directories(xpu_av_vd PUBLIC /opt/intel/oneapi/dnnl/2026.1/include)
endif()

if(XPU_AV_VD_USE_VAE_FASTPATH AND VAE_PERF_OPT_DIR)
    target_include_directories(xpu_av_vd PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        "${VAE_PERF_OPT_DIR}/include")
    target_compile_definitions(xpu_av_vd PUBLIC XPU_AV_VD_USE_VAE_FASTPATH=1)
    find_package(DNNL QUIET)
    if(DNNL_FOUND)
        target_compile_definitions(xpu_av_vd PUBLIC XPU_USE_ONEDNN=1)
        target_compile_definitions(xpu_av_vd PUBLIC XPU_USE_XMX_KERNELS=1)
        target_link_libraries(xpu_av_vd PUBLIC DNNL::dnnl)
    endif()
    set(VAE_PERF_OPT_SRCS "${VAE_PERF_OPT_DIR}/src/vae_perf_opt.cpp")
    target_sources(xpu_av_vd PRIVATE ${VAE_PERF_OPT_SRCS})
    target_include_directories(xpu_av_vd PRIVATE "${VAE_PERF_OPT_DIR}/include")
endif()

target_compile_options(xpu_av_vd PRIVATE $<$<CXX_COMPILER_ID:Intel,IntelLLVM>:-fsycl>)

install(TARGETS xpu_av_vd ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_av_vd)
