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

# phase 37: compile in the TE's OWN joint_matrix fast paths (xmx_fastpath.cpp).
# Default OFF: without it the fast paths fail-closed to the scalar kernels.
# Requires real SYCL (B70); run tests/xmx_inspec_probe.cpp first (gated).
option(TE_ENABLE_XMX_FASTPATH "Compile TE int8/bf16 joint_matrix GEMM fast paths (B70)" OFF)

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
    src/xmx_fastpath.cpp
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
        src/xmx_fastpath.cpp
        ${XMX_KERNELS_SRCS}
    )
    target_compile_options(xpu_qwen3vl_encoder_sycl PRIVATE -fsycl -O3)
    target_link_libraries(xpu_qwen3vl_encoder_sycl PRIVATE SYCL::sycl)
    if(TE_ENABLE_XMX_FASTPATH)
        target_compile_definitions(xpu_qwen3vl_encoder_sycl PRIVATE TE_ENABLE_XMX_FASTPATH=1)
    endif()
endif()

# phase 37: host parity tests (stub SYCL, serial CPU; see tests/README.md).
# Never define TE_ENABLE_XMX_FASTPATH here — the joint_matrix TU is only for
# the device build.
include(CTest)
if(BUILD_TESTING AND NOT XPU_BUILD_SYCL)
    add_executable(test_kernels_oracle
        tests/test_kernels_oracle.cpp src/sycl_kernels.cpp src/qwen3vl_encoder_xpu.cpp src/xmx_fastpath.cpp)
    target_include_directories(test_kernels_oracle PRIVATE
        tests/sycl_stub ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    add_executable(test_xmx_tiling tests/test_xmx_tiling.cpp)
    target_include_directories(test_xmx_tiling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    add_executable(test_xmx_emulation
        tests/test_xmx_emulation.cpp src/sycl_kernels.cpp src/qwen3vl_encoder_xpu.cpp src/xmx_fastpath.cpp)
    target_include_directories(test_xmx_emulation PRIVATE
        tests/sycl_stub ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    add_executable(test_end_to_end
        tests/test_end_to_end.cpp src/sycl_kernels.cpp src/qwen3vl_encoder_xpu.cpp src/xmx_fastpath.cpp)
    target_include_directories(test_end_to_end PRIVATE
        tests/sycl_stub ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    add_test(NAME kernels_oracle COMMAND test_kernels_oracle)
    add_test(NAME xmx_tiling COMMAND test_xmx_tiling)
    add_test(NAME xmx_emulation COMMAND test_xmx_emulation)
    add_test(NAME end_to_end COMMAND test_end_to_end)
    # phase 41: host mirror of the two P41 failures (NaN mechanism + fault
    # sizing) — pure C++, no SYCL.
    add_executable(test_xmx_p41_repro tests/test_xmx_p41_repro.cpp)
    target_include_directories(test_xmx_p41_repro PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    add_test(NAME xmx_p41_repro COMMAND test_xmx_p41_repro)

# phase 38 (preserved in phase 39): host tests for the Phase 26+36 mmap/parser
# integration (CPU-only, host stub; mmap test takes the TE path as arg 1 or
# TE_P38_TE_PATH).  Registered with CTest by the superbuild.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/host_mmap_reader_test.cpp")
    add_executable(xpu_qwen3vl_encoder_host_gemm_test
        tests/host_gemm_modes_test.cpp
        src/sycl_kernels.cpp)
    target_include_directories(xpu_qwen3vl_encoder_host_gemm_test PRIVATE
        tests/sycl_stub ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_options(xpu_qwen3vl_encoder_host_gemm_test PRIVATE -O2)
    add_executable(xpu_qwen3vl_encoder_host_mmap_test
        tests/host_mmap_reader_test.cpp
        src/qwen3vl_encoder_xpu.cpp
        src/sycl_kernels.cpp
        src/xmx_fastpath.cpp)
    target_include_directories(xpu_qwen3vl_encoder_host_mmap_test PRIVATE
        tests/sycl_stub ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_options(xpu_qwen3vl_encoder_host_mmap_test PRIVATE -O2)
endif()
endif()

install(TARGETS xpu_qwen3vl_encoder_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_qwen3vl_encoder)
