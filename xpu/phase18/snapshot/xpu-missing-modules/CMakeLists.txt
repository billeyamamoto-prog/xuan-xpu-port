cmake_minimum_required(VERSION 3.24)
project(xpu_missing_modules LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)  # phase 16: weight_converter.cpp uses std::bit_cast (C++20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Host-only modules (no GPU required):
#   tokenizer, sampler, muxer, weight_converter
# Host library so other modules (pipeline-integration, cli-runner) can link
# the tokenizer/sampler/muxer implementations (phase 16 fix: previously only
# executables were defined, so dependents had nothing to link).
add_library(xpu_missing_modules_host STATIC
    src/tokenizer.cpp
    src/sampler.cpp
    src/muxer.cpp
    src/weight_converter.cpp
)

add_executable(tokenize src/tokenizer.cpp tools/tokenize_main.cpp)
add_executable(sample_schedule src/sampler.cpp tools/sample_schedule_main.cpp)
add_executable(muxer src/muxer.cpp tools/muxer_main.cpp)
add_executable(convert_weights src/weight_converter.cpp tools/convert_weights_main.cpp)

target_link_libraries(tokenize PRIVATE xpu_missing_modules_host)
target_link_libraries(sample_schedule PRIVATE xpu_missing_modules_host)
target_link_libraries(muxer PRIVATE xpu_missing_modules_host)
target_link_libraries(convert_weights PRIVATE xpu_missing_modules_host)

install(TARGETS tokenize sample_schedule muxer convert_weights RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/xpu_missing)
