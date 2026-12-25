cmake_minimum_required(VERSION 3.24)
project(xpu_av_vd LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)  # phase 17: sources use std::bit_cast (C++20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include
                    ${CMAKE_CURRENT_SOURCE_DIR}/src)

# ---------------------------------------------------------------------------
# Optional XMX fast-path dependency. When XPU_USE_XMX_KERNELS=ON, add the
# xpu-xmx-kernels include dir and compile its host reference source so the
# audio/video VAE decode can delegate conv1d/conv_transpose1d/snake/conv3d
# to XmxKernels (oneDNN/XMX). Scalar SYCL remains the default fallback.
# ---------------------------------------------------------------------------
option(XPU_USE_XMX_KERNELS "Enable XMX/oneDNN fast-path integration (B70)" OFF)

set(XMX_KERNELS_DIR "" CACHE STRING "Path to xpu-xmx-kernels dir (sibling tarball)")
if(XPU_USE_XMX_KERNELS AND XMX_KERNELS_DIR)
    include_directories("${XMX_KERNELS_DIR}/include")
    add_compile_definitions(XPU_USE_XMX_KERNELS=1)  # phase 19: sources guard the fast path with #ifdef
    set(XMX_KERNELS_SRCS
        "${XMX_KERNELS_DIR}/src/onednn/xmx_conv1d.cpp"
        "${XMX_KERNELS_DIR}/src/onednn/xmx_conv3d.cpp"
        "${XMX_KERNELS_DIR}/src/onednn/xmx_snake_attn.cpp"
    )
endif()

add_library(xpu_av_vd STATIC
    src/sycl_kernels.hpp
    src/sycl_kernels.cpp
    src/av_vd_xpu.cpp
    ${XMX_KERNELS_SRCS}
)

target_compile_options(xpu_av_vd PRIVATE $<$<CXX_COMPILER_ID:Intel,IntelLLVM>:-fsycl>)

install(TARGETS xpu_av_vd ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_av_vd)
