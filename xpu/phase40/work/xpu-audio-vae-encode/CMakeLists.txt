cmake_minimum_required(VERSION 3.24)
project(xpu_audio_vae_encode LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include
                    ${CMAKE_CURRENT_SOURCE_DIR}/src)

# ---------------------------------------------------------------------------
# Optional XMX fast-path dependency. When XPU_USE_XMX_KERNELS=ON, add the
# xpu-xmx-kernels include dir and compile its host reference source so the
# audio VAE encoder can delegate conv1d/conv_transpose1d/snake to XmxKernels
# (oneDNN/XMX). Scalar SYCL remains the default fallback.
# ---------------------------------------------------------------------------
option(XPU_USE_XMX_KERNELS "Enable XMX/oneDNN fast-path integration (B70)" OFF)

set(XMX_KERNELS_DIR "" CACHE STRING "Path to xpu-xmx-kernels dir (sibling tarball)")
if(XPU_USE_XMX_KERNELS AND XMX_KERNELS_DIR)
    include_directories("${XMX_KERNELS_DIR}/include")
    add_compile_definitions(XPU_USE_XMX_KERNELS=1)  # phase 19: sources guard the fast path with #ifdef
    set(XMX_KERNELS_SRCS
        "${XMX_KERNELS_DIR}/src/onednn/xmx_conv1d.cpp"
        "${XMX_KERNELS_DIR}/src/onednn/xmx_snake_attn.cpp"
    )
endif()

# ---------------------------------------------------------------------------
# Host library + test — compiles on any C++20 host (no GPU, no DPC++).
# Device kernel bodies are stubs; fill in on B70 with icpx -fsycl.
# ---------------------------------------------------------------------------
add_library(xpu_audio_vae_encode_host STATIC
    include/xpu_audio_vae_encode_xpu.hpp
    src/sycl_kernels.hpp
    src/sycl_kernels.cpp
    src/audio_vae_encode_xpu.cpp
    src/audio_lineage_kernels.hpp
    src/audio_lineage_kernels.cpp
    ${XMX_KERNELS_SRCS}
)
target_compile_options(xpu_audio_vae_encode_host PRIVATE -Wall -Wextra -O2)

add_executable(xpu_audio_vae_encode_test
    tests/test_audio_vae_encode.cpp
)
target_link_libraries(xpu_audio_vae_encode_test PRIVATE xpu_audio_vae_encode_host)

# ---------------------------------------------------------------------------
# SYCL device build — on B70 with oneAPI DPC++ 2026.2 / oneDNN 2026.1:
#   icpx -fsycl -O3 -std=c++20 ...
# ---------------------------------------------------------------------------
option(XPU_BUILD_SYCL "Build SYCL device kernels (requires DPC++/oneAPI)" OFF)
if(XPU_BUILD_SYCL)
    find_package(SYCL REQUIRED)
    add_library(xpu_audio_vae_encode_sycl STATIC
        include/xpu_audio_vae_encode_xpu.hpp
        src/sycl_kernels.hpp
        src/sycl_kernels.cpp
        src/audio_vae_encode_xpu.cpp
        src/audio_lineage_kernels.hpp
        src/audio_lineage_kernels.cpp
        ${XMX_KERNELS_SRCS}
    )
    target_compile_options(xpu_audio_vae_encode_sycl PRIVATE -fsycl -O3)
    target_link_libraries(xpu_audio_vae_encode_sycl PRIVATE SYCL::sycl)
endif()

# ---------------------------------------------------------------------------
# Python reference (stdlib only, runs on host)
# ---------------------------------------------------------------------------
set(XPU_PY_REF "${CMAKE_CURRENT_SOURCE_DIR}/python/audio_vae_encode_ref.py")
configure_file(${XPU_PY_REF} ${CMAKE_CURRENT_BINARY_DIR}/audio_vae_encode_ref.py COPYONLY)

install(TARGETS xpu_audio_vae_encode_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_audio_vae_encode)
