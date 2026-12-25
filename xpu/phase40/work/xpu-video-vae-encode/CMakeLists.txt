cmake_minimum_required(VERSION 3.24)
project(xpu_video_vae_encode LANGUAGES CXX)

set(XPU_VAE_ENCODE_VERSION "0.1.0")
set(CMAKE_CXX_STANDARD 20)  # phase 17: sources use std::bit_cast (C++20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# oneAPI / DPC++ toolchain (Intel oneAPI 2026.2 / dnnl 2026.1).
# Source setvars.sh / vars.bat before configuring, or set ONEAPI_ROOT.
# ---------------------------------------------------------------------------
if(DEFINED ENV{ONEAPI_ROOT})
    set(ONEAPI_ROOT "$ENV{ONEAPI_ROOT}")
endif()

# SYCL (DPC++). Prefer CMake's FindSYCL; fall back to a manual include path.
# phase 17: target_compile_options() must come AFTER add_library() — the call
# was here before the target existed, so CMake 3.28 aborts configure; the
# actual -fsycl option is applied below, after the target is created.
find_package(SYCL QUIET)
if(SYCL_FOUND)
    message(STATUS "video-vae-encode: SYCL found (${SYCL_LIBRARY})")
else()
    message(STATUS "FindSYCL not found; assuming dpcpp/icpx driver handles -fsycl")
endif()

# oneDNN (dnnl) — optional for the production conv/GroupNorm swap. Prototype
# uses pure SYCL kernels, so oneDNN is not required to build.
# phase 17: never force XPU_VAE_USE_ONEDNN=ON behind the user's back — an
# explicit -DXPU_VAE_USE_ONEDNN=OFF on the command line must win; otherwise
# the oneDNN 2026.1 target name mismatch (DNNL::dnnl vs dnnl::dnnl) breaks
# the build for users who only want the pure-SYCL prototype.
find_package(dnnl QUIET)
if(dnnl_FOUND AND NOT DEFINED XPU_VAE_USE_ONEDNN)
    set(XPU_VAE_USE_ONEDNN ON CACHE BOOL "Use oneDNN convolution/GroupNorm primitives")
    mark_as_advanced(XPU_VAE_USE_ONEDNN)
endif()

# ---------------------------------------------------------------------------
# Optional XMX fast-path dependency. When XPU_USE_XMX_KERNELS=ON, add the
# xpu-xmx-kernels include dir and compile its host reference source so the
# video VAE encoder can delegate conv3d to XmxKernels::conv3d_bf16. Scalar SYCL
# remains the default fallback.
# ---------------------------------------------------------------------------
option(XPU_USE_XMX_KERNELS "Enable XMX/oneDNN fast-path integration (B70)" OFF)

set(XMX_KERNELS_DIR "" CACHE STRING "Path to xpu-xmx-kernels dir (sibling tarball)")
if(XPU_USE_XMX_KERNELS AND XMX_KERNELS_DIR)
    include_directories("${XMX_KERNELS_DIR}/include")
    add_compile_definitions(XPU_USE_XMX_KERNELS=1)  # phase 19: sources guard the fast path with #ifdef
    set(XMX_KERNELS_SRCS
        "${XMX_KERNELS_DIR}/src/onednn/xmx_conv3d.cpp"
    )
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include
                    ${CMAKE_CURRENT_SOURCE_DIR}/src)

# xuan's safetensors reader is NOT reused here (we ship our own detail_safetensors.hpp
# to keep this module independent of the xuan tree). If you want to share it, add
# the xuan include dir here and link r9700/safetensors.hpp.

add_library(xpu_video_vae_encode STATIC
    src/detail_safetensors.hpp
    src/sycl_kernels.hpp
    src/sycl_kernels.cpp
    src/enc_planners.cpp
    src/video_vae_encode_xpu.cpp
    ${XMX_KERNELS_SRCS}
)

if(XPU_VAE_USE_ONEDNN)
    target_sources(xpu_video_vae_encode PRIVATE src/onednn_conv3d.cpp)
    target_link_libraries(xpu_video_vae_encode PRIVATE dnnl::dnnl)
    target_compile_definitions(xpu_video_vae_encode PRIVATE XPU_VAE_USE_ONEDNN=1)
endif()

# DPC++ needs -fsycl for the translation units that use SYCL. With icpx/dpcpp the
# flag is inferred from <sycl/sycl.hpp> usage in some toolchains; be explicit here.
target_compile_options(xpu_video_vae_encode PRIVATE $<$<CXX_COMPILER_ID:Intel,IntelLLVM>:-fsycl>)

if(XPU_VAE_USE_ONEDNN)
    target_include_directories(xpu_video_vae_encode PRIVATE ${dnnl_INCLUDE_DIRS})
endif()

install(TARGETS xpu_video_vae_encode ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_vae)
