#include "expert-executor-v2.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace edge_moe {
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
ExpertExecutorV2::ExpertExecutorV2(ExpertCacheV2& cache,ggml_backend_t backend)
    : cache_(cache),backend_(backend) {
    if(!backend_ || !ggml_backend_is_cuda(backend_))
        throw std::invalid_argument("CUDA backend required");
    if(ggml_backend_buffer_get_type(cache_.gate()->buffer)!=ggml_backend_get_default_buffer_type(backend_))
        throw std::invalid_argument("Cache/backend device mismatch");
    ctx_.reset(ggml_init({2*1024*1024,nullptr,true}));
    if(!ctx_) throw std::runtime_error("Graph metadata allocation failed");
    auto* c=ctx_.get();
    x_=ggml_new_tensor_3d(c,GGML_TYPE_F32,2048,1,1);
    ids_=ggml_new_tensor_2d(c,GGML_TYPE_I32,8,1);
    auto* g=ggml_mul_mat_id(c,cache_.gate(),x_,ids_);
    auto* u=ggml_mul_mat_id(c,cache_.up(),x_,ids_);
    auto* z=ggml_mul(c,ggml_silu(c,g),u);
    out_=ggml_mul_mat_id(c,cache_.down(),z,ids_);
    graph_=ggml_new_graph_custom(c,128,false);
    ggml_build_forward_expand(graph_,out_);
    // Only activation/ID/intermediate tensors belong to this context.
    work_.reset(ggml_backend_alloc_ctx_tensors(c,backend_));
    if(!work_) throw std::runtime_error("Graph workspace allocation failed");
}
ExpertResult ExpertExecutorV2::forward(int layer,const std::vector<int>& expert_ids,
                                      const std::vector<float>& hidden) {
    if(expert_ids.size()!=8 || hidden.size()!=2048)
        throw std::invalid_argument("V2 expects one token and eight experts");
    auto sorted=expert_ids;
    std::sort(sorted.begin(),sorted.end());
    if(std::adjacent_find(sorted.begin(),sorted.end())!=sorted.end())
        throw std::invalid_argument("Duplicate expert IDs");
    ExpertResult r;
    r.buffer_bytes=ggml_backend_buffer_get_size(work_.get());
    r.output.resize(2048*8);
    r.slot_ids.reserve(8);
    std::vector<ExpertCacheV2::Lease> leases;
    leases.reserve(8);
    auto t=Clock::now();
    // Preserve Router order; all leases live until GPU has finished.
    for(int id:expert_ids) {
        leases.emplace_back(cache_.acquire(layer,id));
        r.slot_ids.push_back(leases.back().slot());
    }
    r.load_ms=ms(t);
    t=Clock::now();
    ggml_backend_tensor_set(x_,hidden.data(),0,hidden.size()*sizeof(float));
    ggml_backend_tensor_set(ids_,r.slot_ids.data(),0,r.slot_ids.size()*sizeof(int32_t));
    r.upload_ms=ms(t); // Only input and IDs, never expert weights.
    t=Clock::now();
    const auto status=ggml_backend_graph_compute(backend_,graph_);
    ggml_backend_synchronize(backend_);
    r.compute_ms=ms(t);
    if(status!=GGML_STATUS_SUCCESS) throw std::runtime_error("Expert graph failed");
    t=Clock::now();
    ggml_backend_tensor_get(out_,r.output.data(),0,r.output.size()*sizeof(float));
    r.download_ms=ms(t);
    return r;
}
} // namespace edge_moe
