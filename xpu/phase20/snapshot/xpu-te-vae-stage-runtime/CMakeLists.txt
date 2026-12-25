cmake_minimum_required(VERSION 3.24)
project(xpu_te_vae_stage_runtime LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Host-only build (no SYCL): uses sycl_compat.hpp stubs, compiles with g++/clang++.
add_library(xpu_te_vae_stage_runtime_host STATIC
    include/stage_runtime.hpp
    include/sycl_compat.hpp
    src/stage_runtime.cpp
)

add_executable(test_stage_runtime
    tests/test_stage_runtime.cpp
)
# stage_runtime.cpp uses VmmStagingAllocator (xpu-vmm-staging-allocator). In the
# superbuild that target already exists (module order: vmm before stage-runtime).
if(TARGET xpu_vmm_staging_allocator_host)
    target_link_libraries(xpu_te_vae_stage_runtime_host
        PUBLIC xpu_vmm_staging_allocator_host)
endif()
target_link_libraries(test_stage_runtime PRIVATE xpu_te_vae_stage_runtime_host)

# SYCL driver + host runtime (B70 / oneAPI DPC++ 2026.2).
# Uncomment on the B70 build host:
#
# add_library(xpu_te_vae_stage_runtime_sycl STATIC
#     include/stage_runtime.hpp
#     include/sycl_compat.hpp
#     src/stage_runtime.cpp
# )
# target_compile_options(xpu_te_vae_stage_runtime_sycl
#     PRIVATE $<CXX_COMPILER_ID:Intel,-fsycl>)

install(TARGETS xpu_te_vae_stage_runtime_host ARCHIVE DESTINATION lib)
install(TARGETS test_stage_runtime RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/xpu_te_vae_stage_runtime)
install(DIRECTORY tests/ DESTINATION share/xpu_te_vae_stage_runtime/tests)
