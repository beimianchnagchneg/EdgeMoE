add_library(edge-moe-store STATIC
    expert-store.cpp
)

target_compile_features(edge-moe-store PUBLIC cxx_std_17)

target_include_directories(edge-moe-store PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(edge-moe-store PUBLIC
    ggml
)

add_executable(test-expert-store
    test-expert-store.cpp
)

target_link_libraries(test-expert-store PRIVATE
    edge-moe-store
)

add_library(edge-moe-cache STATIC
    expert-cache.cpp
)

target_link_libraries(edge-moe-cache PUBLIC
    edge-moe-store
)

add_executable(test-expert-cache
    test-expert-cache.cpp
)

target_link_libraries(test-expert-cache PRIVATE
    edge-moe-cache
)

add_executable(test-model-loader
    test-model-loader.cpp
)

target_link_libraries(test-model-loader PRIVATE
    llama
    edge-moe-cache
)

add_library(edge-moe-executor STATIC
    expert-executor.cpp
)

target_link_libraries(edge-moe-executor PUBLIC
    edge-moe-cache
    ggml
)

add_executable(test-expert-executor
    test-expert-executor.cpp
)

target_link_libraries(test-expert-executor PRIVATE
    edge-moe-executor
)

if (GGML_CUDA)

    add_library(edge-moe-executor-v2 STATIC
        expert-cache-v2.cpp
        expert-executor-v2.cpp
    )

    target_link_libraries(
        edge-moe-executor-v2 PUBLIC
        edge-moe-executor
        ggml-cuda
    )

    add_executable(
        test-expert-executor-v2
        test-expert-executor-v2.cpp
    )

    target_link_libraries(
        test-expert-executor-v2 PRIVATE
        edge-moe-executor-v2
    )

endif()
# EdgeMoE V5: optional expert-major buffered I/O
target_sources(edge-moe-store PRIVATE expert-pack.cpp)
add_executable(edge-moe-pack edge-moe-pack-tool.cpp)
target_link_libraries(edge-moe-pack PRIVATE edge-moe-store)

# EdgeMoE V7: persistent io_uring queue, optional at runtime (QD=0 is V6).
find_path(EDGE_MOE_URING_INCLUDE NAMES liburing.h)
find_library(EDGE_MOE_URING_LIBRARY NAMES uring)
if(NOT EDGE_MOE_URING_INCLUDE OR NOT EDGE_MOE_URING_LIBRARY)
    message(FATAL_ERROR "EdgeMoE V7 needs liburing-dev (sudo apt install liburing-dev)")
endif()
target_sources(edge-moe-store PRIVATE expert-uring.cpp)
target_include_directories(edge-moe-store PRIVATE ${EDGE_MOE_URING_INCLUDE})
target_link_libraries(edge-moe-store PUBLIC ${EDGE_MOE_URING_LIBRARY})
add_executable(bench-expert-uring bench-expert-uring.cpp)
target_link_libraries(bench-expert-uring PRIVATE edge-moe-store)

# EdgeMoE V9.2: dedicated prefetch worker
find_package(Threads REQUIRED)
target_link_libraries(edge-moe-store PUBLIC Threads::Threads)
