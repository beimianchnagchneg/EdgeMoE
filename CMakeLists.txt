cmake_minimum_required(VERSION 3.14...3.28)
project(EdgeMoE LANGUAGES C CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(EDGE_MOE_ROOT_BUILD ON)
    enable_testing()
endif()
add_subdirectory(runtime/llama.cpp)
