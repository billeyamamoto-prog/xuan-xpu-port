cmake_minimum_required(VERSION 3.24)
project(xpu_lora_upscale LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include
                    ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Host-side probe/slab-planning compiles with any C++20 compiler (no GPU).
add_library(xpu_lora_upscale STATIC
    include/lora_fold_xpu.hpp
    include/upscaler_3d_xpu.hpp
    src/lora_fold_xpu.cpp
    src/upscaler_3d_xpu.cpp
)

# SYCL device kernels are built separately on B70 with icpx -fsycl and linked
# against this library when integrating into the xuan-XPU pipeline.
# phase 19: match icpx's CXX_COMPILER_ID (IntelLLVM) so xpu_lora_upscale is a
# real -fsycl target (was a host-stub-only build).
target_compile_options(xpu_lora_upscale PRIVATE $<$<CXX_COMPILER_ID:Intel,IntelLLVM>:-fsycl>)
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    target_link_options(xpu_lora_upscale PRIVATE -fsycl)
endif()

install(TARGETS xpu_lora_upscale ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_lora_upscale)
