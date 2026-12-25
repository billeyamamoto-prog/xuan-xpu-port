cmake_minimum_required(VERSION 3.24)
project(xpu_longctx LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)  # phase 17: sources use std::bit_cast (C++20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include
                    ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Optional XMX fast path dependency. When XPU_USE_XMX_KERNELS=ON, add the
# xpu-xmx-kernels include dir and compile its host reference source into this
# target so that longctx can delegate dense attention to XMX joint_matrix.
# Requires the xpu-xmx-kernels tarball extracted as a sibling directory.
option(XPU_USE_XMX_KERNELS "Enable XMX/oneDNN fast-path integration (B70)" OFF)

set(XMX_KERNELS_DIR "" CACHE STRING "Path to xpu-xmx-kernels dir (sibling tarball)")
if(XPU_USE_XMX_KERNELS AND XMX_KERNELS_DIR)
    include_directories("${XMX_KERNELS_DIR}/include")
    add_compile_definitions(XPU_USE_XMX_KERNELS=1)  # phase 19: sources guard the fast path with #ifdef
    set(XMX_KERNELS_SRCS
        "${XMX_KERNELS_DIR}/src/kernels/xmx_gemm_convrot.cpp"
        "${XMX_KERNELS_DIR}/src/kernels/xmx_rmsnorm_rope.cpp"
        "${XMX_KERNELS_DIR}/src/kernels/xmx_swiglu.cpp"
        "${XMX_KERNELS_DIR}/src/onednn/xmx_conv3d.cpp"
        "${XMX_KERNELS_DIR}/src/onednn/xmx_conv1d.cpp"
        "${XMX_KERNELS_DIR}/src/onednn/xmx_snake_attn.cpp"
    )
endif()

add_library(xpu_longctx STATIC
    include/xpu_longctx_xpu.hpp
    src/sycl_kernels.cpp
    src/xpu_longctx_xpu.cpp
    ${XMX_KERNELS_SRCS}
)

target_compile_options(xpu_longctx PRIVATE $<$<CXX_COMPILER_ID:Intel,IntelLLVM>:-fsycl>)

install(TARGETS xpu_longctx ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_longctx)
