#pragma once
#include "llama.h"
#include "ggml-backend.h"
#include <cstdint>
#include <cstddef>
#include "les-prediction.h"
#include "prefetch-stats.h"
#include "io-profile.h"

namespace edge_moe {
struct BridgeStats {
    uint64_t calls = 0, hits = 0, misses = 0, evictions = 0, bytes_read = 0;
    double load_ms = 0, upload_ms = 0, compute_ms = 0, download_ms = 0;
    size_t pool_bytes = 0, slots = 0;
    bool failed = false;
    LesCounters les{};
    unsigned les_k=0;
    unsigned prefetch_budget=0;
    PrefetchStats prefetch{};
    IOProfile io{};
    uint64_t v12_routes=0, v12_unique=0, v12_peak_pins=0;
    double v12_fence_ms=0;
};
// Experimental single-model, single-context bridge. Destroy context before stop.
LLAMA_API void bridge_start(const char * model_path, size_t cache_bytes);
LLAMA_API void bridge_stop() noexcept;
enum class BridgePhase { prefill, decode };
// Called at a request boundary, or after the last synchronized prefill step.
LLAMA_API void bridge_set_phase(BridgePhase phase);
LLAMA_API BridgeStats bridge_stats();
bool bridge_active() noexcept;
// V4 requires begin -> llama_decode -> llama_synchronize -> finish.
LLAMA_API bool bridge_lookup_active() noexcept;
unsigned bridge_les_k() noexcept;
LLAMA_API void bridge_begin_step();
LLAMA_API void bridge_finish_step(); // caller MUST have synchronized the main context
// Build CPU lookup + native CUDA FFN nodes into the main graph.
ggml_tensor * build_routed_gpu(ggml_context * ctx, ggml_backend_sched_t sched,
                               ggml_backend_t cpu, ggml_tensor * hidden,
                               ggml_tensor * ids, int layer, ggml_tensor * next_logits);
// Builds a CPU scheduling node, not a CPU expert computation.
ggml_tensor * build_routed_node(ggml_context * ctx, ggml_tensor * hidden,
                                ggml_tensor * ids, int layer);
}
