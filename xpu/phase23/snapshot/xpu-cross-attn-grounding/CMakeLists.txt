cmake_minimum_required(VERSION 3.24)
project(xpu_cross_attn_grounding LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include
                    ${CMAKE_CURRENT_SOURCE_DIR}/src)

# ---------------------------------------------------------------------------
# Optional XMX fast-path dependency. When XPU_USE_XMX_KERNELS=ON, add the
# xpu-xmx-kernels include dir so cross-attention can delegate QK/attention to
# XMX joint_matrix / oneDNN matmul. Scalar SYCL remains the default fallback.
# ---------------------------------------------------------------------------
option(XPU_USE_XMX_KERNELS "Enable XMX/oneDNN fast-path integration (B70)" OFF)

set(XMX_KERNELS_DIR "" CACHE STRING "Path to xpu-xmx-kernels dir (sibling tarball)")
if(XPU_USE_XMX_KERNELS AND XMX_KERNELS_DIR)
    include_directories("${XMX_KERNELS_DIR}/include")
    add_compile_definitions(XPU_USE_XMX_KERNELS=1)  # phase 19: sources guard the fast path with #ifdef
    set(XMX_KERNELS_SRCS
        # Future: xpu-xmx-kernels attention kernel when available
    )
endif()

add_library(xpu_cross_attn_grounding_host STATIC
    include/cross_attn_grounding_xpu.hpp
    src/sycl_kernels.hpp
    src/sycl_kernels.cpp
    src/cross_attn_grounding_xpu.cpp
    ${XMX_KERNELS_SRCS}
)
target_compile_options(xpu_cross_attn_grounding_host PRIVATE -Wall -Wextra -O2)

add_executable(xpu_cross_attn_grounding_test
    tests/test_cross_attn_grounding.cpp
)
target_link_libraries(xpu_cross_attn_grounding_test PRIVATE xpu_cross_attn_grounding_host)

# Optional SYCL device build (B70 / oneAPI DPC++ 2026.2).
option(XPU_BUILD_SYCL "Build SYCL device kernels (requires DPC++/oneAPI)" OFF)
if(XPU_BUILD_SYCL)
    find_package(SYCL REQUIRED)
    add_library(xpu_cross_attn_grounding_sycl STATIC
        include/cross_attn_grounding_xpu.hpp
        src/sycl_kernels.hpp
        src/sycl_kernels.cpp
        src/cross_attn_grounding_xpu.cpp
        ${XMX_KERNELS_SRCS}
    )
    target_compile_options(xpu_cross_attn_grounding_sycl PRIVATE -fsycl -O3)
    target_link_libraries(xpu_cross_attn_grounding_sycl PRIVATE SYCL::sycl)
endif()

install(TARGETS xpu_cross_attn_grounding_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_cross_attn_grounding)
