cmake_minimum_required(VERSION 3.24)
project(xpu_xmx_kernels LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---------------------------------------------------------------------------
# Host reference library + test — compiles on any C++20 host (no GPU, no DPC++).
# Device kernel bodies are stubs here; fill in on B70 with icpx -fsycl.
# ---------------------------------------------------------------------------
add_library(xpu_xmx_kernels_host STATIC
    include/xmx_kernels.hpp
    include/xmx_compat.hpp
    src/kernels/xmx_gemm_convrot.cpp
    src/kernels/xmx_rmsnorm_rope.cpp
    src/kernels/xmx_swiglu.cpp
    src/onednn/xmx_conv3d.cpp
    src/onednn/xmx_conv1d.cpp
    src/onednn/xmx_snake_attn.cpp
)
target_compile_options(xpu_xmx_kernels_host PRIVATE -Wall -Wextra -O2)

add_executable(xpu_xmx_kernels_test
    tests/test_xmx_kernels.cpp
)
target_link_libraries(xpu_xmx_kernels_test PRIVATE xpu_xmx_kernels_host)

# ---------------------------------------------------------------------------
# SYCL device build — on B70 with oneAPI DPC++ 2026.2 / oneDNN 2026.1:
#   icpx -fsycl -O3 -std=c++20 ...
# Replace the host reference stubs in src/* with real SYCL joint_matrix /
# oneDNN device kernels. oneDNN 2026.1 provides BF16 matmul/convolution
# primitives with FP32 accumulation.
# ---------------------------------------------------------------------------
option(XPU_BUILD_SYCL "Build SYCL device kernels (requires DPC++/oneAPI)" OFF)
if(XPU_BUILD_SYCL)
    find_package(SYCL REQUIRED)
    add_library(xpu_xmx_kernels_sycl STATIC
        include/xmx_kernels.hpp
        include/xmx_compat.hpp
        src/kernels/xmx_gemm_convrot.cpp
        src/kernels/xmx_rmsnorm_rope.cpp
        src/kernels/xmx_swiglu.cpp
        src/onednn/xmx_conv3d.cpp
        src/onednn/xmx_conv1d.cpp
        src/onednn/xmx_snake_attn.cpp
    )
    target_compile_options(xpu_xmx_kernels_sycl PRIVATE -fsycl -O3)
    target_link_libraries(xpu_xmx_kernels_sycl PRIVATE SYCL::sycl)
endif()

install(TARGETS xpu_xmx_kernels_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_xmx_kernels)
