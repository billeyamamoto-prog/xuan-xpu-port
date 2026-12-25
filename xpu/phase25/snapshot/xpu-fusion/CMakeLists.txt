cmake_minimum_required(VERSION 3.24)
project(xpu_fusion LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)  # phase 17: sources use std::bit_cast (C++20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include
                    ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Optional XMX fast path dependency. When XPU_USE_XMX_KERNELS=ON, add the
# xpu-xmx-kernels include dir and compile its host reference source into this
# target so that fusion can delegate down_proj GEMM and RMSNorm to XMX
# joint_matrix/oneDNN.
option(XPU_USE_XMX_KERNELS "Enable XMX/oneDNN fast-path integration (B70)" OFF)

set(XMX_KERNELS_DIR "" CACHE STRING "Path to xpu-xmx-kernels dir (sibling tarball)")
if(XPU_USE_XMX_KERNELS AND XMX_KERNELS_DIR)
    include_directories("${XMX_KERNELS_DIR}/include")
    # phase 19: the sources guard the XMX fast path with
    # `#ifdef XPU_USE_XMX_KERNELS`; the old CMake never defined the macro, so
    # the fast path was silently compiled out even when the option was ON.
    add_compile_definitions(XPU_USE_XMX_KERNELS=1)
    set(XMX_KERNELS_SRCS
        "${XMX_KERNELS_DIR}/src/kernels/xmx_gemm_convrot.cpp"
        "${XMX_KERNELS_DIR}/src/kernels/xmx_rmsnorm_rope.cpp"
        "${XMX_KERNELS_DIR}/src/kernels/xmx_swiglu.cpp"
        "${XMX_KERNELS_DIR}/src/onednn/xmx_conv3d.cpp"
        "${XMX_KERNELS_DIR}/src/onednn/xmx_conv1d.cpp"
        "${XMX_KERNELS_DIR}/src/onednn/xmx_snake_attn.cpp"
    )
endif()

add_library(xpu_fusion STATIC
    include/xpu_fusion_xpu.hpp
    src/sycl_fusion_kernels.hpp
    src/sycl_fusion_kernels.cpp
    src/xpu_fusion_xpu.cpp
    ${XMX_KERNELS_SRCS}
)

# phase 19: icpx reports CXX_COMPILER_ID=IntelLLVM, so the old Intel-only genex
# never matched and fusion was compiled as a host stub. Match IntelLLVM too so
# xpu_fusion is a real -fsycl target (kept as a fallback for classic icc).
target_compile_options(xpu_fusion PRIVATE $<$<CXX_COMPILER_ID:Intel,IntelLLVM>:-fsycl>)
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    target_link_options(xpu_fusion PRIVATE -fsycl)
endif()

install(TARGETS xpu_fusion ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_fusion)
