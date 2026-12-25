cmake_minimum_required(VERSION 3.24)
project(xpu_lora_upscale_sycl_kernels LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---------------------------------------------------------------------------
# Host reference library + test — compiles on any C++20 host (no GPU, no DPC++).
# Device kernel bodies are SYCL stubs here; fill in on B70 with icpx -fsycl.
# ---------------------------------------------------------------------------
add_library(xpu_lora_upscale_sycl_kernels_host STATIC
    include/lora_fold_kernels.hpp
    include/upscaler_3d_kernels.hpp
    include/xpu_common.hpp
    include/bf16_rne.hpp
    include/sycl_compat.hpp
    src/kernels/lora_fold_kernels.cpp
    src/kernels/xpu_common.cpp
    src/kernels/upscaler_3d_kernels.cpp
)
target_compile_options(xpu_lora_upscale_sycl_kernels_host PRIVATE -Wall -Wextra -O2)

add_executable(xpu_lora_upscale_sycl_kernels_test
    tests/test_lora_upscale_kernels.cpp
)
target_link_libraries(xpu_lora_upscale_sycl_kernels_test PRIVATE xpu_lora_upscale_sycl_kernels_host)

# ---------------------------------------------------------------------------
# SYCL device build — on B70 with oneAPI DPC++ 2026.2 / oneDNN 2026.1:
#   icpx -fsycl -O3 -std=c++20 ...
# Replace host reference stubs in src/kernels/* with real SYCL device kernels
# (joint_matrix for GEMM/ConvRot, L3-tiled im2col+GEMM for Stage C).
# ---------------------------------------------------------------------------
option(XPU_BUILD_SYCL "Build SYCL device kernels (requires DPC++/oneAPI)" OFF)
if(XPU_BUILD_SYCL)
    find_package(SYCL REQUIRED)
    add_library(xpu_lora_upscale_sycl_kernels_sycl STATIC
        include/lora_fold_kernels.hpp
        include/upscaler_3d_kernels.hpp
        include/xpu_common.hpp
        include/bf16_rne.hpp
        include/sycl_compat.hpp
        src/kernels/lora_fold_kernels.cpp
        src/kernels/xpu_common.cpp
        src/kernels/upscaler_3d_kernels.cpp
    )
    target_compile_options(xpu_lora_upscale_sycl_kernels_sycl PRIVATE -fsycl -O3)
    target_link_libraries(xpu_lora_upscale_sycl_kernels_sycl PRIVATE SYCL::sycl)
endif()

install(TARGETS xpu_lora_upscale_sycl_kernels_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_lora_upscale_sycl_kernels)
