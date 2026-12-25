cmake_minimum_required(VERSION 3.24)
project(xpu_conditioning LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---------------------------------------------------------------------------
# Host reference library — compiles on any C++20 host (no GPU needed).
# Validates bf16 RNE, GEMM accumulation/rounding, RMSNorm, QK RoPE, condition
# proj, patch embed, token refiner, AdaLN against torch/ComfyUI bf16 gold.
# ---------------------------------------------------------------------------
add_library(xpu_conditioning_host STATIC
    include/conditioning_xpu.hpp
    include/bf16_compat.hpp
    include/sycl_compat.hpp
    src/conditioning_xpu.cpp
)
target_compile_options(xpu_conditioning_host PRIVATE -Wall -Wextra -O2)

# Test driver (host only)
add_executable(xpu_conditioning_test
    src/test_conditioning.cpp
)
target_link_libraries(xpu_conditioning_test PRIVATE xpu_conditioning_host)

# ---------------------------------------------------------------------------
# SYCL device build — on B70 with oneAPI DPC++ 2026.2:
#   icpx -fsycl -O3 -std=c++20 ...
# Device kernels replace the host reference stubs in conditioning_xpu.cpp.
# ---------------------------------------------------------------------------
option(XPU_BUILD_SYCL "Build SYCL device kernels (requires DPC++/oneAPI)" OFF)
if(XPU_BUILD_SYCL)
    find_package(SYCL REQUIRED)
    add_library(xpu_conditioning_sycl STATIC
        include/conditioning_xpu.hpp
        src/conditioning_xpu.cpp
    )
    target_compile_options(xpu_conditioning_sycl PRIVATE -fsycl -O3)
    target_link_libraries(xpu_conditioning_sycl PRIVATE SYCL::sycl)
endif()

install(TARGETS xpu_conditioning_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_conditioning)
