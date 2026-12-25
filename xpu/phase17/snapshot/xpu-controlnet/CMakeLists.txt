cmake_minimum_required(VERSION 3.24)
project(xpu_controlnet LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---------------------------------------------------------------------------
# Host library + test — compiles on any C++20 host (no GPU, no DPC++).
# ControlNet is conditioning-side only; no SYCL device kernels are required
# for control hint injection (hints are conditioning tokens packed into the
# H3 multimodal packed layout). If future work adds ControlNet model inference
# (control hint -> control features), SYCL kernels would be added here.
# ---------------------------------------------------------------------------
add_library(xpu_controlnet_host STATIC
    include/controlnet_kernels.hpp
    include/sycl_compat.hpp
    include/bf16_rne.hpp
    src/controlnet_kernels.cpp
)
target_compile_options(xpu_controlnet_host PRIVATE -Wall -Wextra -O2)

add_executable(xpu_controlnet_test
    tests/test_controlnet.cpp
)
target_link_libraries(xpu_controlnet_test PRIVATE xpu_controlnet_host)

# ---------------------------------------------------------------------------
# SYCL device build — on B70 with oneAPI DPC++ 2026.2 / oneDNN 2026.1:
#   icpx -fsycl -O3 -std=c++20 ...
# Not required for control hint injection; reserved for future ControlNet
# model inference kernels.
# ---------------------------------------------------------------------------
option(XPU_BUILD_SYCL "Build SYCL device kernels (requires DPC++/oneAPI)" OFF)
if(XPU_BUILD_SYCL)
    find_package(SYCL REQUIRED)
    add_library(xpu_controlnet_sycl STATIC
        include/controlnet_kernels.hpp
        include/sycl_compat.hpp
        include/bf16_rne.hpp
        src/controlnet_kernels.cpp
    )
    target_compile_options(xpu_controlnet_sycl PRIVATE -fsycl -O3)
    target_link_libraries(xpu_controlnet_sycl PRIVATE SYCL::sycl)
endif()

install(TARGETS xpu_controlnet_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_controlnet)
