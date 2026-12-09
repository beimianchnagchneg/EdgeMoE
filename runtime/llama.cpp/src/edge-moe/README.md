# EdgeMoE V2 — mapped expert cache and persistent executor

Copy the five files in `src/edge-moe/` into the same directory in your existing llama.cpp checkout. Keep the V1 files for regression tests and test-model-loader. Apply the following small edits to the existing files. This is a Jetson CUDA-only experiment, not a complete MoE inference runtime.

## 1. ExpertStore: read directly into separate Gate / Up / Down slots

In `src/edge-moe/expert-store.h`, add to the public section of `ExpertStore`:

```cpp
void load_expert_split(int layer, int expert,
                       void* gate, void* up, void* down,
                       size_t matrix_capacity) const;
```

In `src/edge-moe/expert-store.cpp`, inside `namespace edge_moe`, add:

```cpp
void ExpertStore::load_expert_split(int layer, int expert,
                                     void* gate, void* up, void* down,
                                     size_t matrix_capacity) const {
    const auto& idx = layer_index(layer);
    if (expert < 0 || expert >= NUM_EXPERTS)
        throw std::out_of_range("Invalid expert ID");
    if (!gate || !up || !down || matrix_capacity < MATRIX_BYTES)
        throw std::invalid_argument("Invalid slot buffers");
    read_exact(idx.gate.offset + uint64_t(expert)*idx.gate.stride, gate, MATRIX_BYTES);
    read_exact(idx.up.offset + uint64_t(expert)*idx.up.stride, up, MATRIX_BYTES);
    read_exact(idx.down.offset + uint64_t(expert)*idx.down.stride, down, MATRIX_BYTES);
}
```

Do not remove the original `load_expert()`; the V1 tests still use it.

## 2. ggml CUDA backend: mapped allocation with correct ownership

In `ggml/include/ggml-cuda.h`, inside the existing extern C block, add:

```cpp
GGML_BACKEND_API ggml_backend_buffer_t ggml_backend_cuda_edge_mapped_buffer(
    int device, size_t bytes, void ** host_ptr);
```

In `ggml/src/ggml-cuda/ggml-cuda.cu`, find the existing `ggml_backend_cuda_buffer_context` struct. Add member:

```cpp
void * edge_host_ptr = nullptr;
```

Replace the destructor body (leave the constructor and remaining code unchanged):

```cpp
~ggml_backend_cuda_buffer_context() {
    if (edge_host_ptr) {
        CUDA_CHECK(cudaFreeHost(edge_host_ptr));
    } else {
        CUDA_CHECK(cudaFree(dev_ptr));
    }
}
```

Immediately after the definition of `ggml_backend_cuda_buffer_type(int device)`, add this new function. For Jetson NVIDIA CUDA only:

```cpp
ggml_backend_buffer_t ggml_backend_cuda_edge_mapped_buffer(
        int device, size_t bytes, void ** host_ptr) {
    if (!host_ptr) return nullptr;
    *host_ptr = nullptr;
    if (!bytes || device < 0 || device >= ggml_backend_cuda_get_device_count())
        return nullptr;
    auto buft = ggml_backend_cuda_buffer_type(device);
    if (!buft) return nullptr;
    ggml_cuda_set_device(device);
    void * host = nullptr;
    void * gpu = nullptr;
    auto err = cudaHostAlloc(&host, bytes, cudaHostAllocMapped);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("EdgeMoE mapped allocation: %s\n", cudaGetErrorString(err));
        return nullptr;
    }
    err = cudaHostGetDevicePointer(&gpu, host, 0);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("EdgeMoE mapped pointer: %s\n", cudaGetErrorString(err));
        cudaFreeHost(host);
        return nullptr;
    }
    auto * ctx = new ggml_backend_cuda_buffer_context(device, gpu);
    ctx->edge_host_ptr = host;
    auto buffer = ggml_backend_buffer_init(
        buft, ggml_backend_cuda_buffer_interface, ctx, bytes);
    if (!buffer) { delete ctx; return nullptr; }
    *host_ptr = host;
    return buffer;
}
```

Do not call `ggml_backend_tensor_set()` on the mapped weight tensors. The CPU fills the same backing pages through the host pointer, and ggml CUDA reads their device mapping. Only release the cache after all GPU use is complete. The existing CUDA buffer callbacks and device buffer type are retained; the new buffer uses a different allocation/free path. This is intended for the tested single-device direct graph path, not all possible ggml scheduler/copy operations.

## 3. Build integration

Append to `src/edge-moe/CMakeLists.txt` (retain previous targets):

```cmake
if (GGML_CUDA)
    add_library(edge-moe-executor-v2 STATIC
        expert-cache-v2.cpp expert-executor-v2.cpp)
    target_link_libraries(edge-moe-executor-v2 PUBLIC
        edge-moe-executor ggml-cuda)
    add_executable(test-expert-executor-v2 test-expert-executor-v2.cpp)
    target_link_libraries(test-expert-executor-v2 PRIVATE edge-moe-executor-v2)
endif()
```

Build on Jetson (disable dynamic backend loading to link the custom CUDA API, and disable CUDA Graph capture for this initial correctness test):

```bash
cmake -S . -B build -DGGML_CUDA=ON -DGGML_BACKEND_DL=OFF \
    -DGGML_CUDA_GRAPHS=OFF -DCMAKE_CUDA_ARCHITECTURES=87 \
    -DCMAKE_BUILD_TYPE=Release
cmake --build build --target test-expert-executor-v2 -j4
./build/bin/test-expert-executor-v2 "$HOME/models/Qwen3.5-35B-A3B-Q4_K_M.gguf"
```

If the binary is not in build/bin, locate it with `find build -name test-expert-executor-v2 -type f`.

## 4. Acceptance criteria and limitations

- V2 outputs match V1 on layer changes, permuted expert IDs and forced eviction (relative L2 <= 0.02, a provisional tolerance, not a model quality guarantee).
- All 8 repeated expert accesses hit the cache and no new expert bytes are read. Pinned slots cannot be overwritten.
- V2 reports warm median latency after 5 warm-up iterations and 20 timed iterations; uploads are input activations and slot IDs only, not weights.
- Pool memory is allocated once. Test uses 12 slots for eviction then 256 MiB budget (151 slots; 254.8125 MiB data). Do not start with several GiB of pinned RAM. Increase gradually while watching `tegrastats`.
- Graph is fixed to single-token Top-8. The CPU/GPU graph still synchronizes per layer; no concurrent access, prefetch, Direct I/O, strict W4A16 or model integration yet. Reads still use Page Cache. Orin mapped host memory generally does not benefit from GPU L2 caching, so compare warm compute performance to V1 rather than assuming a speedup.
- Cache lookup uses a fixed array; eviction scans slots for LRU (O(N) on misses). Buffer lifetime is RAII, slot lifetime protected until synchronous GPU work completes. No concurrent threads are supported.
- The upstream API is version dependent. The original repository/commit and CUDA runtime are not available in the authoring environment; real compilation and execution must be verified on your Jetson. If your local ggml has a different buffer context or tensor allocation API, do not force this patch; share the relevant definitions and compiler error.
