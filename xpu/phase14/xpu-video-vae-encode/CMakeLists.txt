cmake_minimum_required(VERSION 3.24)
project(xpu_video_vae_encode LANGUAGES CXX)

set(XPU_VAE_ENCODE_VERSION "0.1.0")
set(CMAKE_CXX_STANDARD 17)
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
find_package(SYCL QUIET)
if(SYCL_FOUND)
    target_compile_options(xpu_video_vae_encode PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fsycl>)
else()
    message(STATUS "FindSYCL not found; assuming dpcpp/icpx driver handles -fsycl")
endif()

# oneDNN (dnnl) — optional for the production conv/GroupNorm swap. Prototype
# uses pure SYCL kernels, so oneDNN is not required to build.
find_package(dnnl QUIET)
if(dnnl_FOUND)
    set(XPU_VAE_USE_ONEDNN ON CACHE BOOL "Use oneDNN convolution/GroupNorm primitives")
    mark_as_advanced(XPU_VAE_USE_ONEDNN)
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
    src/enc_onednn.hpp
    src/enc_onednn.cpp
    src/video_vae_encode_xpu.cpp
)

# DPC++ needs -fsycl for the translation units that use SYCL. With icpx/dpcpp the
# flag is inferred from <sycl/sycl.hpp> usage in some toolchains; be explicit here.
target_compile_options(xpu_video_vae_encode PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fsycl>)

# oneDNN (dnnl) fast path: requires the oneAPI dnnl 2026.1 headers + libdnnl.so.
# examples: -DXPU_VAE_ONEDNN_INCLUDE=/opt/intel/oneapi/dnnl/2026.1/include
#           -DXPU_VAE_ONEDNN_LIB=/opt/intel/oneapi/dnnl/2026.1/lib
set(XPU_VAE_ONEDNN_INCLUDE "/opt/intel/oneapi/dnnl/2026.1/include" CACHE PATH "oneDNN include dir")
set(XPU_VAE_ONEDNN_LIB "/opt/intel/oneapi/dnnl/2026.1/lib" CACHE PATH "oneDNN lib dir")
if(EXISTS "${XPU_VAE_ONEDNN_INCLUDE}/oneapi/dnnl/dnnl.hpp")
    target_include_directories(xpu_video_vae_encode PRIVATE ${XPU_VAE_ONEDNN_INCLUDE})
    target_link_options(xpu_video_vae_encode PUBLIC "-Wl,-rpath,${XPU_VAE_ONEDNN_LIB}")
    target_link_libraries(xpu_video_vae_encode PUBLIC ${XPU_VAE_ONEDNN_LIB}/libdnnl.so)
    target_compile_definitions(xpu_video_vae_encode PRIVATE XPU_VAE_USE_ONEDNN=1)
else()
    message(STATUS "oneDNN headers not found at ${XPU_VAE_ONEDNN_INCLUDE}; SYCL reference path only")
endif()

install(TARGETS xpu_video_vae_encode ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_vae)
