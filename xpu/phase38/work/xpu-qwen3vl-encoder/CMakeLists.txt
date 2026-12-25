cmake_minimum_required(VERSION 3.24)
project(xpu_qwen3vl_encoder LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# Optional XMX fast-path dependency. When XPU_USE_XMX_KERNELS=ON, add the
# xpu-xmx-kernels include dir and compile its host reference source so TE can
# delegate QKV/gate/up/down/o_proj GEMMs and RMSNorm+RoPE to XmxKernels
# joint_matrix/oneDNN. Scalar SYCL remains the default fallback.
# ---------------------------------------------------------------------------
option(XPU_USE_XMX_KERNELS "Enable XMX/oneDNN fast-path integration (B70)" OFF)

set(XMX_KERNELS_DIR "" CACHE STRING "Path to xpu-xmx-kernels dir (sibling tarball)")
if(XPU_USE_XMX_KERNELS AND XMX_KERNELS_DIR)
    include_directories("${XMX_KERNELS_DIR}/include")
    add_compile_definitions(XPU_USE_XMX_KERNELS=1)  # phase 19: sources guard the fast path with #ifdef
    set(XMX_KERNELS_SRCS
        "${XMX_KERNELS_DIR}/src/kernels/xmx_gemm_convrot.cpp"
        "${XMX_KERNELS_DIR}/src/kernels/xmx_rmsnorm_rope.cpp"
        "${XMX_KERNELS_DIR}/src/kernels/xmx_swiglu.cpp"
    )
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include
                    ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Host reference + Qwen3-VL TE stage/encode (item 23).
# Compiles on any C++20 host via the shared sycl_compat.hpp stub
# (<sycl/sycl.hpp> is mapped to it through xpu-superbuild/common/sycl/).
add_library(xpu_qwen3vl_encoder_host STATIC
    include/qwen3vl_encoder_xpu.hpp
    src/qwen3vl_encoder_xpu.cpp
    src/sycl_kernels.cpp
    ${XMX_KERNELS_SRCS}
)
target_compile_options(xpu_qwen3vl_encoder_host PRIVATE -Wall -Wextra -O2)

# Optional SYCL device build (B70 / oneAPI DPC++ 2026.2).
# Enable with -DXPU_BUILD_SYCL=ON (declared globally by xpu-superbuild).
if(XPU_BUILD_SYCL)
    find_package(SYCL REQUIRED)
    add_library(xpu_qwen3vl_encoder_sycl STATIC
        include/qwen3vl_encoder_xpu.hpp
        src/qwen3vl_encoder_xpu.cpp
        src/sycl_kernels.cpp
        ${XMX_KERNELS_SRCS}
    )
    target_compile_options(xpu_qwen3vl_encoder_sycl PRIVATE -fsycl -O3)
    target_link_libraries(xpu_qwen3vl_encoder_sycl PRIVATE SYCL::sycl)
endif()


# ---------------------------------------------------------------------------
# phase 38: host (CPU-only) tests for the Phase 26+36 TE integration:
#   xpu_qwen3vl_encoder_host_mmap_test  — SafetensorsView mmap/pread fallback,
#       bounds / close / error paths, host RSS (no full-file copy)
#   xpu_qwen3vl_encoder_host_gemm_test  — TE_GEMM_MODE kernel parity
#       (scalar reference vs ilp/ilp2/vec/coal) on CPU
# Both run on the host stub (no GPU); the mmap test needs a safetensors path
# (arg 1).  Registered with CTest by the superbuild (see its _xpup19_tests).
# ---------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/host_mmap_reader_test.cpp")
    add_executable(xpu_qwen3vl_encoder_host_mmap_test
        tests/host_mmap_reader_test.cpp
        src/qwen3vl_encoder_xpu.cpp
        src/sycl_kernels.cpp)
    target_include_directories(xpu_qwen3vl_encoder_host_mmap_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_options(xpu_qwen3vl_encoder_host_mmap_test PRIVATE -O2)
    add_executable(xpu_qwen3vl_encoder_host_gemm_test
        tests/host_gemm_modes_test.cpp
        src/sycl_kernels.cpp)
    target_include_directories(xpu_qwen3vl_encoder_host_gemm_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_options(xpu_qwen3vl_encoder_host_gemm_test PRIVATE -O2)
endif()

install(TARGETS xpu_qwen3vl_encoder_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_qwen3vl_encoder)
