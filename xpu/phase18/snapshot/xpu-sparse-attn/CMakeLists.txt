cmake_minimum_required(VERSION 3.24)
project(xpu_sparse_attn LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Host reference + Spark/Sol sparse attention (item 19).
# Compiles on any C++20 host via the shared sycl_compat.hpp stub
# (<sycl/sycl.hpp> is mapped to it through xpu-superbuild/common/sycl/).
add_library(xpu_sparse_attn_host STATIC
    include/attn_sparse_xpu.hpp
    src/attn_sparse_xpu.cpp
)
target_compile_options(xpu_sparse_attn_host PRIVATE -Wall -Wextra -O2)

# Optional SYCL device build (B70 / oneAPI DPC++ 2026.2).
if(XPU_BUILD_SYCL)
    find_package(SYCL REQUIRED)
    add_library(xpu_sparse_attn_sycl STATIC
        include/attn_sparse_xpu.hpp
        src/attn_sparse_xpu.cpp
    )
    target_compile_options(xpu_sparse_attn_sycl PRIVATE -fsycl -O3)
    target_link_libraries(xpu_sparse_attn_sycl PRIVATE SYCL::sycl)
endif()

install(TARGETS xpu_sparse_attn_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_sparse_attn)
