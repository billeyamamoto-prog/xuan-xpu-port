cmake_minimum_required(VERSION 3.24)
project(xpu_preprocess LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Host reference + test — compiles on any C++20 host (no GPU, no DPC++).
add_library(xpu_preprocess_host STATIC
    include/preprocess_xpu.hpp
    src/preprocess_xpu.cpp
)
target_compile_options(xpu_preprocess_host PRIVATE -Wall -Wextra -O2)

add_executable(xpu_preprocess_test
    src/test_preprocess.cpp
)
target_link_libraries(xpu_preprocess_test PRIVATE xpu_preprocess_host)

install(TARGETS xpu_preprocess_host ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xpu_preprocess)
