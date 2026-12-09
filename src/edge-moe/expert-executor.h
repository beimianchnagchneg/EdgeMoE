#pragma once

#include "expert-cache.h"
#include "ggml-backend.h"

#include <vector>
#include <cstdint>

namespace edge_moe {

struct ExpertResult {
    std::vector<int32_t> slot_ids;
    std::vector<float> output;

    double load_ms = 0;
    double upload_ms = 0;
    double compute_ms = 0;
    double download_ms = 0;

    size_t buffer_bytes = 0;
};

class ExpertExecutor {
public:
    ExpertExecutor(
        ExpertCache& cache,
        ggml_backend_t backend
    );

    ExpertResult forward(
        int layer,
        const std::vector<int>& expert_ids,
        const std::vector<float>& hidden
    );

private:
    ExpertCache& cache_;
    ggml_backend_t backend_;
};

} // namespace edge_moe