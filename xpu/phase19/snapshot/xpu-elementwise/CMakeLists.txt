cmake_minimum_required(VERSION 3.24)
project(xpu_elementwise LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Host reference + test — compiles on any C++20 host (no GPU, no DPC++).
add_library(xpu_elementwise_host STATIC
    include/elementwise_xpu.hpp
    include/bf16_rne.hpp
    src/elementwise_xpu.cpp
)
target_compile_options(xpu_elementwise_host PRIVATE -Wall -Wextra -O2)

add_executable(xpu_elementwise_test
    tests/test_elementwise.cpp
)
target_link_libraries(xpu_elementwise_test PRIVATE xpu_elementwise_host)

install(TARGETS xpu_elementwise_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_elementwise)
