cmake_minimum_required(VERSION 3.24)
project(xpu_bf16_attn LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Optional XMX fast path dependency. When XPU_USE_XMX_KERNELS=ON, add the
# xpu-xmx-kernels include dir and compile its host reference source into this
# target so that bf16-attn can delegate attention_bf16 to XMX joint_matrix.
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

# Host reference + Ref2VA bf16 attention (item 26).
# Compiles on any C++20 host via the shared sycl_compat.hpp stub
# (<sycl/sycl.hpp> is mapped to it through xpu-superbuild/common/sycl/).
add_library(xpu_bf16_attn_host STATIC
    include/xpu_bf16_attn.hpp
    src/xpu_bf16_attn.cpp
    ${XMX_KERNELS_SRCS}
)
target_compile_options(xpu_bf16_attn_host PRIVATE -Wall -Wextra -O2)

# Optional SYCL device build (B70 / oneAPI DPC++ 2026.2).
if(XPU_BUILD_SYCL)
    find_package(SYCL REQUIRED)
    add_library(xpu_bf16_attn_sycl STATIC
        include/xpu_bf16_attn.hpp
        src/xpu_bf16_attn.cpp
        ${XMX_KERNELS_SRCS}
    )
    target_compile_options(xpu_bf16_attn_sycl PRIVATE -fsycl -O3)
    target_link_libraries(xpu_bf16_attn_sycl PRIVATE SYCL::sycl)
endif()

install(TARGETS xpu_bf16_attn_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_bf16_attn)
