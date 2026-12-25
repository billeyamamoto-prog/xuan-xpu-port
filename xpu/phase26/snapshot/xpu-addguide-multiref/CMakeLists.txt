cmake_minimum_required(VERSION 3.24)
project(xpu_addguide_multiref LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Host reference + AddGuide / denoise mask / multi-reference input (item 25).
# Compiles on any C++20 host via the shared sycl_compat.hpp stub
# (<sycl/sycl.hpp> is mapped to it through xpu-superbuild/common/sycl/).
add_library(xpu_addguide_multiref_host STATIC
    include/xpu_addguide.hpp
    src/xpu_addguide_layout.cpp
)
target_compile_options(xpu_addguide_multiref_host PRIVATE -Wall -Wextra -O2)

# Optional SYCL device build (B70 / oneAPI DPC++ 2026.2).
if(XPU_BUILD_SYCL)
    find_package(SYCL REQUIRED)
    add_library(xpu_addguide_multiref_sycl STATIC
        include/xpu_addguide.hpp
        src/xpu_addguide_layout.cpp
    )
    target_compile_options(xpu_addguide_multiref_sycl PRIVATE -fsycl -O3)
    target_link_libraries(xpu_addguide_multiref_sycl PRIVATE SYCL::sycl)
endif()

# Python module (no build step; parsed/verified by test_all.sh).
add_custom_target(xpu_addguide_multiref_python
    COMMAND ${CMAKE_COMMAND} -E echo "xpu-addguide-multiref: Python module present (python/xpu_addguide_pipeline.py)"
    COMMENT "xpu-addguide-multiref: Python module present"
    VERBATIM
)

install(TARGETS xpu_addguide_multiref_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_addguide_multiref)
install(DIRECTORY python/ DESTINATION share/xpu-addguide-multiref/python)
