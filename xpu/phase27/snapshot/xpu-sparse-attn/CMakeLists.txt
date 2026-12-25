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

add_executable(xpu_sparse_attn_test
    tests/test_sparse_attn.cpp
)
target_link_libraries(xpu_sparse_attn_test PRIVATE xpu_sparse_attn_host)

# Optional SYCL device build (B70 / oneAPI DPC++ 2026.2).
# Compiled only when XPU_BUILD_SYCL=ON AND the selected C++ compiler is
# DPC++ (icpx/icx, CMake id "IntelLLVM"). With any other compiler the flag
# is ignored with a warning and only the host targets are configured.
if(XPU_BUILD_SYCL)
    if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
        add_library(xpu_sparse_attn_sycl STATIC
            include/attn_sparse_xpu.hpp
            src/attn_sparse_xpu.cpp
        )
        target_compile_options(xpu_sparse_attn_sycl PRIVATE
            -fsycl -O3 -Wall -Wextra)
        # Optional ahead-of-time build for the B70 (DG2):
        #   -fsycl-targets=spir64_gen -Xsycl-target-backend "-device dg2"
    else()
        message(WARNING
            "XPU_BUILD_SYCL=ON but CMAKE_CXX_COMPILER is not DPC++ "
            "(icpx/icx); configuring host targets only.")
    endif()
endif()

install(TARGETS xpu_sparse_attn_host ARCHIVE DESTINATION lib)
install(TARGETS xpu_sparse_attn_test RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/xpu_sparse_attn)
