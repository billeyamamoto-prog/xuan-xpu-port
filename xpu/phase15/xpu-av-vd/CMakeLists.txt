cmake_minimum_required(VERSION 3.24)
project(xpu_av_vd LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include
                    ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_library(xpu_av_vd STATIC
    src/sycl_kernels.hpp
    src/sycl_kernels.cpp
    src/av_vd_xpu.cpp
)

target_compile_options(xpu_av_vd PRIVATE $<CXX_COMPILER_ID:Intel,-fsycl>)

install(TARGETS xpu_av_vd ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_av_vd)
