#pragma once
#include "expert-cache-v2.h"
#include "expert-executor.h" // reuse ExpertResult

namespace edge_moe {
// Synchronous, one token, exactly eight routed experts. Backend and cache outlive this executor.
class ExpertExecutorV2 {
public:
    ExpertExecutorV2(ExpertCacheV2& cache, ggml_backend_t backend);
    ExpertExecutorV2(const ExpertExecutorV2&) = delete;
    ExpertExecutorV2& operator=(const ExpertExecutorV2&) = delete;
    ExpertResult forward(int layer,const std::vector<int>& expert_ids,
                         const std::vector<float>& hidden);
private:
    ExpertCacheV2& cache_;
    ggml_backend_t backend_;
    ggml_tensor *x_=nullptr,*ids_=nullptr,*out_=nullptr;
    ggml_cgraph* graph_=nullptr;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx_{nullptr,ggml_free};
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> work_{nullptr,ggml_backend_buffer_free};
};
} // namespace edge_moe
