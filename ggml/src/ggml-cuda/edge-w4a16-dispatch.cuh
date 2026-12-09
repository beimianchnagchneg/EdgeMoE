#pragma once
// Include into ggml-cuda.cu after its own headers and before mul_mat_id.
#include "edge-w4a16.cuh"
#include "edge-w4a16-vector.cuh"
#include "edge-v12-grouped.cuh"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static int edge_v11_mode() {
    static const int mode=[] {
        const char* v=std::getenv("EDGE_MOE_V11");
        if (!v || !std::strcmp(v,"0")) return 0;
        if (!std::strcmp(v,"1")) return 1;
        if (!std::strcmp(v,"2")) return 2; // F32 operand diagnostic
        std::fprintf(stderr,"[EdgeMoE V11] invalid mode (expected 0, 1 or 2)\n");
        std::abort();
    }();
    return mode;
}
static int edge_v11_pool_kind(const ggml_tensor* w) {
    if (!w) return -1;
    if (!std::strcmp(w->name,"edge_pool_gate")) return 0;
    if (!std::strcmp(w->name,"edge_pool_up")) return 1;
    if (!std::strcmp(w->name,"edge_pool_down")) return 2;
    return -1;
}
static int edge_v111_variant() {
    static const int v=[] {
        const char* s=std::getenv("EDGE_MOE_V111");
        if (!s || !std::strcmp(s,"0")) return 0;
        if (!std::strcmp(s,"1")) return 1;
        if (!std::strcmp(s,"2")) return 2;
        std::fprintf(stderr,"[EdgeMoE V11.1] expected variant 0, 1 or 2\n"); std::abort();
    }();
    return v;
}
static bool edge_v12_try_batch(ggml_backend_cuda_context& ctx,ggml_tensor* dst,int kind){
    const auto* w=dst->src[0];const auto* x=dst->src[1];const auto* ids=dst->src[2];
    const int k=kind==2?512:2048,m=kind==2?2048:512,xe=kind==2?8:1,n=int(ids->ne[1]);
    if(n<2||n>128||!x||!w->data||!x->data||!ids->data||!dst->data||
       w->type!=GGML_TYPE_Q4_K||x->type!=GGML_TYPE_F32||ids->type!=GGML_TYPE_I32||dst->type!=GGML_TYPE_F32||
       w->ne[0]!=k||w->ne[1]!=m||w->ne[2]<=0||w->ne[2]>10240||w->ne[3]!=1||w->nb[0]!=144||w->nb[1]!=size_t(k/256)*144||w->nb[2]!=w->nb[1]*m||
       x->ne[0]!=k||x->ne[1]!=xe||x->ne[2]!=n||x->ne[3]!=1||!ggml_is_contiguous(x)||
       ids->ne[0]!=8||ids->ne[2]!=1||ids->ne[3]!=1||!ggml_is_contiguous(ids)||
       dst->ne[0]!=m||dst->ne[1]!=8||dst->ne[2]!=n||dst->ne[3]!=1||!ggml_is_contiguous(dst)){
        std::fprintf(stderr,"[EdgeMoE V12] unsupported batched pool layout: %s\n",w->name);std::abort();}
    const auto* prev = dst->src[3];
    // The final down keeps the layer output's public tensor name. The alias
    // still points to the first wave's sparse down allocation.
    const bool sparse = std::strstr(dst->name,"_sparse") != nullptr ||
        (kind==2 && prev && dst->view_src &&
         std::strstr(dst->view_src->name,"_down_sparse") != nullptr);
    if (prev && (!sparse || kind!=2 || prev->data!=dst->data)) {
        std::fprintf(stderr,"[EdgeMoE sparse] %s invalid alias: prev=%s %p dst=%p view=%s view_data=%p offset=%zu\n",
                     dst->name,prev->name,prev->data,dst->data,dst->view_src?dst->view_src->name:"NONE",
                     dst->view_src?dst->view_src->data:nullptr,dst->view_offs);
        std::abort();
    }
    for(int i=4;i<GGML_MAX_SRC;++i)if(dst->src[i]){
        std::fprintf(stderr,"[EdgeMoE sparse] unexpected source %d on %s\n",i,dst->name);
        std::abort();
    }
    static const bool down_n8 = [] {
        const char* v=std::getenv("EDGE_MOE_DOWN_N8");
        return v && std::strcmp(v,"1")==0;
    }();
    static const int policy=[](){const char* v=std::getenv("EDGE_MOE_V12_KERNEL");if(!v||!std::strcmp(v,"2"))return 2;if(!std::strcmp(v,"0"))return 0;if(!std::strcmp(v,"1"))return 1;std::fprintf(stderr,"V12_KERNEL must be 0, 1, or 2\n");std::abort();}();
    const bool ready = !std::strncmp(dst->name, "edge_rf_ready_", 14) ||
                       std::strstr(ids->name, "edge_rf_ready_lookup");
    const bool missing = !std::strncmp(dst->name, "edge_rf_miss_", 13) ||
                         std::strstr(ids->name, "edge_rf_miss_lookup");
    if ((ready && missing) || ((ready || missing) && policy != 2)) {
        std::fprintf(stderr, "[EdgeMoE ready-first] inconsistent split flags or kernel policy\n");
        std::abort();
    }
    const int wave = ready ? 1 : missing ? 2 : 0;
    if (sparse && (!wave || down_n8)) {
        std::fprintf(stderr,"[EdgeMoE sparse] invalid wave/narrow: %s %d %d\n",dst->name,wave,int(down_n8));
        std::abort();
    }
    const bool narrow = down_n8 && kind==2 && policy==2;
    if(policy==0){
        // Matched batch/route baseline: same lookup; launch unchanged V11.1 VEC GEMV for each token.
        for(int t=0;t<n;++t)CUDA_CHECK((edge_v111::launch<4,1>(ctx.stream(),k,m,int(w->ne[2]),8,w->data,
            static_cast<const float*>(x->data)+size_t(t)*xe*k,static_cast<const int32_t*>(ids->data)+t*8,
            static_cast<float*>(dst->data)+size_t(t)*8*m,w->nb[1],w->nb[2],xe==1?0:size_t(k)*4,size_t(m)*4,4)));
    }else {
        ggml_cuda_pool_alloc<edge_v12_cuda::GroupPlan> plan(ctx.pool(),1);
        CUDA_CHECK(edge_v12_cuda::launch(ctx.stream(),k,m,int(w->ne[2]),n,xe,w->data,static_cast<const float*>(x->data),static_cast<const int32_t*>(ids->data),static_cast<float*>(dst->data),w->nb[1],w->nb[2],policy==2,plan.get(),wave,narrow,sparse,sparse && ready && kind==2));
    }
    static std::atomic<unsigned> seen{0};if(!(seen.fetch_or(1u<<kind,std::memory_order_relaxed)&(1u<<kind)))std::fprintf(stderr,"[EdgeMoE V12] kernel=%s batch=%d policy=%d narrow_down=%d sparse=%d\n",w->name,n,policy,int(narrow),int(sparse));
    return true;
}

static bool edge_v11_try(ggml_backend_cuda_context& ctx,ggml_tensor* dst) {
    const int mode=edge_v11_mode();

    const auto* w=dst->src[0]; const auto* x=dst->src[1]; const auto* ids=dst->src[2];
    const int kind=edge_v11_pool_kind(w);
    if (kind<0) return false;
    if(ids && ids->ne[1]>1){
        if(mode!=1){std::fprintf(stderr,"[EdgeMoE V12] batch requires W4A16 mode=1\n");std::abort();}
        return edge_v12_try_batch(ctx,dst,kind);
    }
    if (!mode) return false;
    // Fail closed for targeted pool: a shape/stride change must not silently
    // fall back to Q8 and be counted as a W4A16 run.
    const int k=kind==2?512:2048, m=kind==2?2048:512;
    if (!x || !ids || !w->data || !x->data || !ids->data || !dst->data ||
        w->type!=GGML_TYPE_Q4_K || x->type!=GGML_TYPE_F32 || ids->type!=GGML_TYPE_I32 || dst->type!=GGML_TYPE_F32 ||
        w->ne[0]!=k || w->ne[1]!=m || w->ne[2]<=0 || w->ne[2]>10240 || w->ne[3]!=1 ||
        w->nb[0]!=144 || w->nb[1]!=size_t(k/256)*144 || w->nb[2]!=w->nb[1]*m ||
        x->ne[0]!=k || x->ne[1]!=(kind==2?8:1) || x->ne[2]!=1 || x->ne[3]!=1 ||
        x->nb[0]!=sizeof(float) || x->nb[1]!=size_t(k)*sizeof(float) ||
        ids->ne[0]!=8 || ids->ne[1]!=1 || ids->ne[2]!=1 || ids->ne[3]!=1 || ids->nb[0]!=sizeof(int32_t) ||
        dst->ne[0]!=m || dst->ne[1]!=8 || dst->ne[2]!=1 || dst->ne[3]!=1 ||
        dst->nb[0]!=sizeof(float) || dst->nb[1]!=size_t(m)*sizeof(float)) {
        std::fprintf(stderr,"[EdgeMoE V11] unsupported pool MUL_MAT_ID shape/stride: %s\n",w->name);
        std::abort();
    }
    for (int i=3;i<GGML_MAX_SRC;++i) {
        if (dst->src[i]) { std::fprintf(stderr,"[EdgeMoE V11] unexpected extra input\n"); std::abort(); }
    }
    static const int warps=[] {
        const char* v=std::getenv("EDGE_MOE_V11_WARPS");
        if (!v || !std::strcmp(v,"4")) return 4;
        if (!std::strcmp(v,"8")) return 8;
        if (!std::strcmp(v,"2")) return 2;
        std::fprintf(stderr,"[EdgeMoE V11] WARPS must be 2, 4 or 8\n"); std::abort();
    }();
    const size_t xs=x->ne[1]==1 ? 0 : x->nb[1];
#define EDGE_V11_LAUNCH(W,H) edge_v11::launch<W,H>(ctx.stream(),k,m,int(w->ne[2]),8,w->data, \
        static_cast<const float*>(x->data),static_cast<const int32_t*>(ids->data),static_cast<float*>(dst->data), \
        w->nb[1],w->nb[2],xs,dst->nb[1],ids->nb[0])
    const int variant=edge_v111_variant();
    if (variant && mode!=1) {
        std::fprintf(stderr,"[EdgeMoE V11.1] optimized variants require EDGE_MOE_V11=1\n"); std::abort();
    }
#define EDGE_V111_LAUNCH(W,V) edge_v111::launch<W,V>(ctx.stream(),k,m,int(w->ne[2]),8,w->data, \
        static_cast<const float*>(x->data),static_cast<const int32_t*>(ids->data),static_cast<float*>(dst->data), \
        w->nb[1],w->nb[2],xs,dst->nb[1],ids->nb[0])
    cudaError_t err;
    if (variant==1) {
        if (warps==2) err=EDGE_V111_LAUNCH(2,1);
        else if (warps==4) err=EDGE_V111_LAUNCH(4,1);
        else err=EDGE_V111_LAUNCH(8,1);
    } else if (variant==2) {
        if (warps==2) err=EDGE_V111_LAUNCH(2,2);
        else if (warps==4) err=EDGE_V111_LAUNCH(4,2);
        else err=EDGE_V111_LAUNCH(8,2);
    } else if (mode==1) {
        if (warps==2) err=EDGE_V11_LAUNCH(2,true);
        else if (warps==4) err=EDGE_V11_LAUNCH(4,true);
        else err=EDGE_V11_LAUNCH(8,true);
    } else {
        if (warps==2) err=EDGE_V11_LAUNCH(2,false);
        else if (warps==4) err=EDGE_V11_LAUNCH(4,false);
        else err=EDGE_V11_LAUNCH(8,false);
    }
#undef EDGE_V111_LAUNCH
#undef EDGE_V11_LAUNCH
    CUDA_CHECK(err);
    static std::atomic<unsigned> seen{0};
    const unsigned bit=1u<<kind;
    if (!(seen.fetch_or(bit,std::memory_order_relaxed)&bit))
        std::fprintf(stderr,"[EdgeMoE V11] kernel=%s mode=%s warps=%d K=%d M=%d top8 variant=%d\n",w->name,mode==1?"W4A16":"W4A32",warps,k,m,variant);
    // Use only in a coverage check; stderr logging is not a timed benchmark.
    static const bool trace=[] {const char* v=std::getenv("EDGE_MOE_V11_TRACE");return v && !std::strcmp(v,"1");}();
    if (trace) std::fprintf(stderr,"[V11 launch] %s\n",w->name);
    return true;
}
