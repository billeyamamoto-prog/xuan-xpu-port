# Independent CMake project for the xuan XPU PoC (does NOT touch the root HIP CMakeLists.txt).
cmake_minimum_required(VERSION 3.24)
project(xuan_xpu_poc LANGUAGES CXX)

set(CMAKE_CXX_COMPILER icpx CACHE STRING "Use the oneAPI DPC++ compiler" FORCE)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# bench_xpu.cpp includes src/xuan_i8_gemm.cpp directly (single TU). We compile only the driver
# and expose src/ on the include path so the same setup as the manual icpx command line is used.
add_executable(xpu_bench bench_xpu.cpp)
target_include_directories(xpu_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(xpu_bench PRIVATE -fsycl -O3 -std=c++20)
target_link_options(xpu_bench PRIVATE -fsycl)
