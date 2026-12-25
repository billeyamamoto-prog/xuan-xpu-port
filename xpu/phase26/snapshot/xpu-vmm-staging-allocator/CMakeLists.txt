cmake_minimum_required(VERSION 3.24)
project(xpu_vmm_staging_allocator LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Host-only build (no SYCL): uses sycl_compat.hpp stubs, compiles with g++/clang++.
add_library(xpu_vmm_staging_allocator_host STATIC
    include/vmm_staging_allocator.hpp
    include/sycl_compat.hpp
    src/vmm_staging_allocator.cpp
)

add_executable(test_vmm_staging_allocator
    tests/test_vmm_staging_allocator.cpp
)
target_link_libraries(test_vmm_staging_allocator PRIVATE xpu_vmm_staging_allocator_host)

# SYCL build (B70 / oneAPI DPC++ 2026.2). Uncomment on the B70 build host:
#
# add_library(xpu_vmm_staging_allocator_sycl STATIC
#     include/vmm_staging_allocator.hpp
#     include/sycl_compat.hpp
#     src/vmm_staging_allocator.cpp
# )
# target_compile_options(xpu_vmm_staging_allocator_sycl
#     PRIVATE $<CXX_COMPILER_ID:Intel,-fsycl>)

install(TARGETS xpu_vmm_staging_allocator_host ARCHIVE DESTINATION lib)
install(TARGETS test_vmm_staging_allocator RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/xpu_vmm_staging_allocator)
install(DIRECTORY tests/ DESTINATION share/xpu_vmm_staging_allocator/tests)
